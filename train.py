"""
GRPO Training

Prerequisite
------------
Run precompute_embeddings.py once per data split first.
"""
import argparse
import torch

from .models import UnifiedModel
from .trainer import GRPOTrainer
from .data import GRPODataset


def main():
    parser = argparse.ArgumentParser()
    # ---- Data ----
    parser.add_argument("--filled-file", default="datasets/train_filled.jsonl")
    parser.add_argument("--data-file", default="datasets/train_users.jsonl")
    parser.add_argument("--template-file", default="datasets/template.json")
    parser.add_argument("--val-filled-file", default="datasets/val_filled.jsonl")
    parser.add_argument("--val-data-file", default="datasets/val_users.jsonl")
    parser.add_argument("--domain", choices=["auto", "movielens", "amazon_books"],
                        default="auto")

    # ---- Embedding caches ----
    parser.add_argument("--cache-dir", default="datasets/cache/train")
    parser.add_argument("--val-cache-dir", default="datasets/cache/val")

    # ---- Base LLM (frozen) ----
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")

    # ---- Policy architecture ----
    parser.add_argument(
        "--policy-type",
        choices=["elementwise", "elementwise_mlp"],
        default="elementwise",
        help="Elementwise fusion with a Transformer or shared MLP head.",
    )
    parser.add_argument("--init-checkpoint", default=None,
                        help="Optional: initialise the policy from this "
                             "checkpoint before GRPO training. Useful for "
                             "SFT → GRPO finetune. If None (default), "
                             "policy starts from random init.")

    # ---- Policy transformer hyperparams ----
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)

    # ---- GRPO ----
    parser.add_argument("--B", type=int, default=24,
                        help="Masks per GRPO group (direct Bernoulli sampling).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-updates", type=int, default=1)
    parser.add_argument("--n-candidates", type=int, default=10)
    parser.add_argument("--n-candidate-groups", type=int, default=1)

    # ---- Tree attention toggle (explicit --with-tree / --no-tree) 
    tree_group = parser.add_mutually_exclusive_group()
    tree_group.add_argument(
        "--with-tree", dest="use_tree", action="store_true",
        help="Use tree attention in the evaluator (default). "
             "Caches the shared prefix and dimension bank once per user.",
    )
    tree_group.add_argument(
        "--no-tree", dest="use_tree", action="store_false",
        help="Disable tree attention. Every mask runs a full prompt forward "
             "(naive baseline, useful for ablation / timing).",
    )
    parser.set_defaults(use_tree=True)

    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="Optional KL penalty; default 0 disables it.")

    # ---- Entropy bonus (sum form, annealed) ----
    parser.add_argument("--entropy-beta-start", type=float, default=0.005,
                        help="Initial entropy bonus weight (sum form). "
                             "Loss = PG_loss - beta * sum_d H(p_d).")
    parser.add_argument("--entropy-beta-end", type=float, default=0.0,
                        help="Final entropy bonus weight after anneal.")
    parser.add_argument("--anneal-steps", type=int, default=None,
                        help="Steps over which to linearly anneal beta and "
                             "step-on logit_clip. Default: total_planned_steps / 2.")

    # ---- Logit clip annealing (off → on) ----
    parser.add_argument("--logit-clip-target", type=float, default=0.0,
                        help="Target logit clip after anneal_steps/2. "
                             "0 = always off. 3.0 = sigmoid bounded to [0.05, 0.95] "
                             "in late training.")

    # ---- Sparsity penalty ----
    parser.add_argument("--sparsity-K", type=int, default=6,
                        help="Target max number of selected dims (upper bound).")
    parser.add_argument("--sparsity-K-low", type=int, default=0,
                        help="Target min number of selected dims (lower bound). "
                             "Penalty triggers if k < K_low. Default 0 = no lower "
                             "bound (single-sided hinge). Set to e.g. 3 to "
                             "prevent collapse to k=1.")
    parser.add_argument("--sparsity-lambda", type=float, default=0.05,
                        help="Penalty weight: R_total = R - lambda * "
                             "(max(0, K_low - k) + max(0, k - K_high)).")

    # ---- Best-of-N validation ----
    parser.add_argument("--n-best-of", type=int, default=16,
                        help="Validation: enumerate 2^k_valid masks, pick top-N most "
                             "likely under the policy, score each via evaluator, "
                             "report best.")

    # ---- Validation ----
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--val-size", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-steps-before-stop", type=int, default=100)

    # ---- IO ----
    parser.add_argument("--output-dir", default="checkpoints/grpo_v4")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Datasets ----
    dataset = GRPODataset(
        filled_path=args.filled_file,
        data_path=args.data_file,
        template_path=args.template_file,
        n_candidates=args.n_candidates,
        n_candidate_groups=args.n_candidate_groups,
        cache_dir=args.cache_dir,
        domain=args.domain,
    )
    domain = dataset.domain

    val_dataset = None
    if args.val_filled_file and args.val_data_file:
        if args.val_cache_dir is None:
            raise ValueError(
                "--val-cache-dir is required when --val-filled-file/--val-data-file "
                "are passed."
            )
        print("\n[Loading validation set]")
        val_dataset = GRPODataset(
            filled_path=args.val_filled_file,
            data_path=args.val_data_file,
            template_path=args.template_file,
            n_candidates=args.n_candidates,
            n_candidate_groups=1,
            seed=999,
            cache_dir=args.val_cache_dir,
            domain=domain,
        )

    model = UnifiedModel(
        model_name=args.model,
        n_dims=dataset.n_dims,
        policy_type=args.policy_type,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        logit_clip=3.0,                            # initial (will be annealed by trainer)
        device=device,
        domain=domain,
    ).to(device)

    # ---- Optional: init policy from checkpoint (SFT → GRPO finetune) ----
    if args.init_checkpoint:
        print(f"[train] initialising policy from {args.init_checkpoint}")
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        state_dict = ckpt["policy"] if isinstance(ckpt, dict) and "policy" in ckpt else ckpt
        missing, unexpected = model.policy.load_state_dict(state_dict, strict=False)
        if missing and len(missing) > 5:
            raise RuntimeError(
                f"More than 5 missing keys when loading init_checkpoint — "
                f"likely policy_type mismatch (have {args.policy_type}). "
                f"Missing: {missing[:3]}"
            )
        print(f"[train] checkpoint loaded "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        print("[train] policy initialised from RANDOM (no init_checkpoint)")

    # ---- Trainer ----
    trainer = GRPOTrainer(
        model=model,
        dataset=dataset,
        val_dataset=val_dataset,
        B=args.B,
        lr=args.lr,
        epochs=args.epochs,
        clip_eps=args.clip_eps,
        batch_size=args.batch_size,
        n_updates=args.n_updates,
        kl_coef=args.kl_coef,
        entropy_beta_start=args.entropy_beta_start,
        entropy_beta_end=args.entropy_beta_end,
        logit_clip_target=args.logit_clip_target,
        anneal_steps=args.anneal_steps,
        sparsity_lambda=args.sparsity_lambda,
        sparsity_K=args.sparsity_K,
        sparsity_K_low=args.sparsity_K_low,
        n_best_of=args.n_best_of,
        log_every=args.log_every,
        save_every=args.save_every,
        output_dir=args.output_dir,
        use_tree=args.use_tree,
        val_every=args.val_every,
        val_size=args.val_size,
        patience=args.patience,
        min_steps_before_stop=args.min_steps_before_stop,
    )

    trainer.train()


if __name__ == "__main__":
    main()
