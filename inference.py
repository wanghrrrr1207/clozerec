"""
Inference / Test-set evaluation for the trained policy.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .models import UnifiedModel


def load_user_data(data_path: str) -> dict[str, dict]:
    users = {}
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid = rec.get("user_id")
            if uid is None:
                continue
            users[str(uid)] = rec
    return users


def _template_text(template: dict, index: int) -> str:
    for key in ("template", "template_text", "text", "filled_text"):
        value = template.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    dimension = template.get("dimension", f"dimension_{index}")
    return f"{dimension}: {{slot}}"


def _history_for_prompt(user: dict) -> list[dict]:
    history = (user.get("profile_history") or []) + (user.get("recent_history") or [])
    keep = ("title", "genres", "categories")
    return [{key: item[key] for key in keep if item.get(key) is not None}
            for item in history]


@torch.no_grad()
def generate_selected_profile(
    model: UnifiedModel,
    templates: list[dict],
    selected_indices: list[int],
    user: dict,
    max_new_tokens: int,
) -> list[str]:
    if not selected_indices:
        return [""] * len(templates)
    selected = [
        {"index": index, "template": _template_text(templates[index], index)}
        for index in selected_indices
    ]
    prompt = (
        "Fill each blank profile template using only evidence in the user history. "
        "Replace {slot}, [SLOT], <slot>, or the blank area. Be concise and do not "
        "to its complete filled template.\n\n"
        f"Templates:\n{json.dumps(selected, ensure_ascii=False)}\n\n"
        f"User history:\n{json.dumps(_history_for_prompt(user), ensure_ascii=False)}"
    )
    messages = [
        {"role": "system", "content": "You create evidence-grounded user profiles."},
        {"role": "user", "content": prompt},
    ]
    rendered = model.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = model.tokenizer(rendered, return_tensors="pt").to(model.device)
    generated = model.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=model.tokenizer.pad_token_id,
    )
    answer = model.tokenizer.decode(
        generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end < start:
        raise ValueError(f"Qwen did not return a JSON object: {answer[:200]!r}")
    values = json.loads(answer[start:end + 1])
    profile = [""] * len(templates)
    for index in selected_indices:
        value = values.get(str(index), values.get(index))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Qwen omitted selected template index {index}")
        profile[index] = value.strip()
    return profile


def load_eval_candidates(eval_path: str) -> list[dict]:
    records = []
    with open(eval_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument("--eval-candidates",
                        default="datasets/eval_candidates.jsonl")
    parser.add_argument("--data-file", default="datasets/test_users.jsonl",
                        help="JSONL containing user history keyed by user_id.")
    parser.add_argument("--template-file", default="datasets/template.json")
    parser.add_argument("--cache-dir", default="datasets/cache/test")
    parser.add_argument("--domain", choices=["movielens", "amazon_books"],
                        default="movielens")

    # Model
    parser.add_argument("--checkpoint",
                        default="checkpoints/elementwise/best/policy.pt",
                        help="Path to policy.pt. Required for --mask-mode=policy / policy_topn.")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--policy-type",
                        choices=["elementwise", "elementwise_mlp"],
                        default="elementwise",
                        help="Must match the policy architecture used at training.")

    # Mask source
    parser.add_argument("--mask-mode",
                        choices=["policy", "policy_topn", "empty", "all", "random", "random_bernoulli"],
                        default="policy",
                        help="policy: stochastic sample N masks (matches val).\n"
                             "policy_topn: deterministic top-N by likelihood (legacy).\n"
                             "empty/all/random: baselines.")
    parser.add_argument("--random-k", type=int, default=4)
    parser.add_argument("--random-bernoulli-p", type=float, default=0.5,
                        help="For --mask-mode=random_bernoulli: probability "
                             "each valid dim is selected.")

    # Policy hyperparams (must match training)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--logit-clip", type=float, default=3.0,
                        help="MUST match the value used at training "
                             "(trainer's final/anneal_target value, not the "
                             "init value). Default 3.0.")

    parser.add_argument("--n-best-of", type=int, default=16,
                        help="Number of candidate masks to sample/enumerate "
                             "before retaining the most likely one.")

    # Tree attention toggle (explicit --with-tree / --no-tree, default ON)
    tree_group = parser.add_mutually_exclusive_group()
    tree_group.add_argument(
        "--with-tree", dest="use_tree", action="store_true",
        help="Use tree attention in the evaluator (default).",
    )
    tree_group.add_argument(
        "--no-tree", dest="use_tree", action="store_false",
        help="Disable tree attention (naive per-mask full forward).",
    )
    parser.set_defaults(use_tree=True)

    parser.add_argument("--seed", type=int, default=0,
                        help="RNG seed for stochastic sampling (mask_mode=policy). "
                             "Set to a fixed value for reproducible test metrics.")

    # Output
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--per-user-output", default=None)
    parser.add_argument("--save-mask-ensemble-dir", default=None,
                        help="If set, save one JSON per user with the selected "
                             "mask and generated profile for replay.")
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--profile-max-new-tokens", type=int, default=768)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_tree = args.use_tree
    save_mask_dir = Path(args.save_mask_ensemble_dir) if args.save_mask_ensemble_dir else None
    if save_mask_dir is not None:
        save_mask_dir.mkdir(parents=True, exist_ok=True)

    # Reproducibility for stochastic sampling
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---------- Load templates and metadata ----------
    with open(args.template_file) as f:
        tpl_data = json.load(f)
    templates = tpl_data["templates"] if isinstance(tpl_data, dict) else tpl_data
    n_dims = len(templates)
    print(f"[inference] n_dims = {n_dims}")

    # ---------- Load eval candidates ----------
    print(f"[inference] loading eval candidates from {args.eval_candidates}")
    eval_records = load_eval_candidates(args.eval_candidates)
    print(f"[inference] loaded {len(eval_records)} eval records")

    # ---------- Load user histories used to fill selected templates ----------
    print(f"[inference] loading user histories from {args.data_file}")
    users = load_user_data(args.data_file)
    print(f"[inference] loaded {len(users)} user histories")

    # ---------- Load cached embeddings ----------
    print(f"[inference] loading embeddings from {args.cache_dir}")
    cache_dir = Path(args.cache_dir)
    user_emb_pt = cache_dir / "user_emb_raw.pt"
    dim_emb_pt = cache_dir / "dim_emb_raw.pt"
    meta_json = cache_dir / "meta.json"
    if not user_emb_pt.exists() or not dim_emb_pt.exists():
        raise FileNotFoundError(
            f"Missing user_emb_raw.pt or dim_emb_raw.pt in {cache_dir} — "
            f"run precompute_embeddings.py first."
        )
    user_emb_cache = torch.load(user_emb_pt, map_location="cpu", weights_only=True)
    dim_emb_cache = torch.load(dim_emb_pt, map_location="cpu", weights_only=True)
    cache_meta = {}
    if meta_json.exists():
        with open(meta_json) as f:
            cache_meta = json.load(f)
    print(f"[inference] cached: {len(user_emb_cache)} users, meta={cache_meta}")

    # ---------- Build model ----------
    print(f"[inference] building model {args.model} "
          f"(frozen LLM + trainable policy={args.policy_type})")
    model = UnifiedModel(
        model_name=args.model,
        n_dims=n_dims,
        policy_type=args.policy_type,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
        logit_clip=args.logit_clip,           # MATCH training
        device=device,
        domain=args.domain,
    ).to(device)

    # ---------- Load policy checkpoint ----------
    if args.mask_mode in ("policy", "policy_topn"):
        if args.checkpoint is None:
            raise ValueError(
                f"--checkpoint is required when --mask-mode={args.mask_mode}."
            )
        print(f"[inference] loading policy checkpoint from {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
        if isinstance(ckpt, dict) and "policy" in ckpt:
            state_dict = ckpt["policy"]
        else:
            state_dict = ckpt
        missing, unexpected = model.policy.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[inference] WARNING: missing keys in checkpoint: {missing}")
        if unexpected:
            print(f"[inference] WARNING: unexpected keys in checkpoint: {unexpected}")
        print("[inference] checkpoint loaded successfully")
    else:
        print(f"[inference] mask_mode={args.mask_mode}: skipping policy checkpoint load")

    if not model._letter_ids:
        raise RuntimeError(
            "The evaluator requires letter tokens A-J to each be a single token."
        )
    print(f"[inference] use_tree       = {use_tree}")
    print(f"[inference] mask_mode      = {args.mask_mode}")
    print(f"[inference] logit_clip     = {args.logit_clip}")

    # ---------- Inference loop ----------
    model.evaluator_mode()

    sum_ndcg5 = 0.0
    sum_ndcg10 = 0.0
    sum_hr1 = 0.0
    sum_hr3 = 0.0
    sum_k_top1 = 0.0
    n_processed = 0
    n_skipped = 0
    skip_reasons = {"no_history": 0, "no_emb": 0, "profile_generation": 0,
                    "n_cand_mismatch": 0}

    per_user_records: list[dict] = []
    t0 = time.time()

    records = eval_records[:args.max_users] if args.max_users else eval_records

    for record_idx, record in enumerate(records):
        user_id = record["user_id"]

        candidate_items = record["candidate_items"]
        positive_idx = record["positive_idx"]

        if user_id not in users:
            n_skipped += 1
            skip_reasons["no_history"] += 1
            continue

        if user_id not in user_emb_cache or user_id not in dim_emb_cache:
            n_skipped += 1
            skip_reasons["no_emb"] += 1
            continue

        # Every blank template is eligible for selection. The policy still uses
        # the cached dimension embeddings; profile text is generated only after
        # the policy chooses dimensions.
        dim_valid = [True] * n_dims

        if len(candidate_items) > 10:
            skip_reasons["n_cand_mismatch"] += 1
            n_skipped += 1
            continue

        user_emb_raw = user_emb_cache[user_id].to(device, non_blocking=True)
        dim_emb_raw = dim_emb_cache[user_id].to(device, non_blocking=True)
        valid_mask = torch.tensor(dim_valid, device=device, dtype=torch.float)

        # ---- Step 1: Construct masks based on mask_mode ----
        if args.mask_mode == "policy":
            # MATCH val: stochastic sample (no torch.no_grad needed; policy.sample
            # internally uses no_grad and switches to eval mode)
            top_masks, top_log_probs = model.policy.sample(
                user_emb_raw, dim_emb_raw,
                valid_mask=valid_mask, n_samples=args.n_best_of,
            )                                                   # (N, n_dims), (N,)
            for d in range(n_dims):
                if not dim_valid[d]:
                    top_masks[:, d] = 0

        elif args.mask_mode == "policy_topn":
            # Legacy deterministic top-N for comparison only
            with torch.no_grad():
                top_masks, top_log_probs = model.policy.top_n_by_likelihood(
                    user_emb_raw, dim_emb_raw,
                    valid_mask=valid_mask, n=args.n_best_of,
                )
            for d in range(n_dims):
                if not dim_valid[d]:
                    top_masks[:, d] = 0

        elif args.mask_mode == "empty":
            top_masks = torch.zeros(1, n_dims, device=device, dtype=torch.float)

        elif args.mask_mode == "all":
            top_masks = valid_mask.unsqueeze(0).clone().float()

        elif args.mask_mode == "random":
            random_excluded_dims = {1, 2, 9, 12}
            valid_indices = [
                d for d in range(n_dims)
                if dim_valid[d] and d not in random_excluded_dims
            ]
            n_valid = len(valid_indices)
            k = min(args.random_k, n_valid)
            base_seed = abs(hash(user_id)) % (2**31)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(base_seed)
            perm = torch.randperm(n_valid, generator=rng).tolist()
            picked = [valid_indices[i] for i in perm[:k]]
            top_masks = torch.zeros(1, n_dims, device=device)
            top_masks[0, picked] = 1.0

        elif args.mask_mode == "random_bernoulli":
            # Each user, each dim: independent Bernoulli(p) -> mask
            # k is not fixed and varies by user.
            # Mean k ≈ p * n_valid.
            valid_indices = [d for d in range(n_dims) if dim_valid[d]]
            n_valid = len(valid_indices)
            base_seed = abs(hash(user_id)) % (2**31)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(base_seed)
            draws = torch.bernoulli(
                torch.full((n_valid,), args.random_bernoulli_p), generator=rng,
            )
            if draws.sum() == 0 and n_valid > 0:
                draws[torch.randint(n_valid, (1,), generator=rng).item()] = 1.0
            top_masks = torch.zeros(1, n_dims, device=device)
            top_masks[0, valid_indices] = draws.to(device)

        else:
            raise ValueError(f"Unknown mask_mode: {args.mask_mode}")

        # ---- Keep one mask; ranking never averages across masks ----
        if top_masks.shape[0] > 1:
            if args.mask_mode == "policy":
                selected_mask_idx = int(top_log_probs.argmax().item())
            else:
                # policy_topn is already likelihood-sorted. Random baselines
                # have no policy likelihood, so use their first seeded draw.
                selected_mask_idx = 0
            top_masks = top_masks[selected_mask_idx:selected_mask_idx + 1]

        # ---- Mask diagnostics (the selected mask is shared across groups) ----
        mask_sums = top_masks.sum(dim=-1).float()
        k_top1 = float(mask_sums[0].item())
        final_mask = (top_masks[0] > 0.5).tolist()
        chosen_dim_indices = [d for d, is_on in enumerate(final_mask) if is_on]
        # ---- Step 2: fill only the selected blank templates with local Qwen ----
        try:
            dim_texts = generate_selected_profile(
                model=model,
                templates=templates,
                selected_indices=chosen_dim_indices,
                user=users[user_id],
                max_new_tokens=args.profile_max_new_tokens,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            n_skipped += 1
            skip_reasons["profile_generation"] += 1
            print(f"[inference] skipping user {user_id}: {exc}")
            continue
        chosen_dim_texts = [dim_texts[d] for d in chosen_dim_indices]

        if save_mask_dir is not None:
            payload = {
                "user_id": user_id,
                "dim_texts": dim_texts,
                "dim_valid": dim_valid,
                "selected_mask": top_masks[0].detach().cpu().tolist(),
                "k_top1": k_top1,
                "final_profile_mask": [int(v) for v in final_mask],
                "final_profile_dim_indices": chosen_dim_indices,
                "final_profile_dim_texts": chosen_dim_texts,
                "mask_mode": args.mask_mode,
                "seed": args.seed if args.mask_mode == "policy" else None,
            }
            (save_mask_dir / f"{user_id}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2)
            )

        # ---- Rank candidates with setwise_v2 ----
        with torch.no_grad():
            result = model.eval_setwise_batched_v2(
                dim_texts=dim_texts,
                masks=top_masks,
                candidate_items=candidate_items,
                positive_idx=positive_idx,
                use_tree=use_tree,
                user_id=user_id,
            )

        final_scores = result["scores"].to(device)[0]
        sorted_indices = torch.argsort(-final_scores)
        rank = (sorted_indices == positive_idx).nonzero(as_tuple=True)[0].item() + 1
        ndcg10 = 1.0 / math.log2(rank + 1)
        ndcg5 = ndcg10 if rank <= 5 else 0.0
        hr1 = 1.0 if rank == 1 else 0.0
        hr3 = 1.0 if rank <= 3 else 0.0

        sum_ndcg5 += ndcg5
        sum_ndcg10 += ndcg10
        sum_hr1 += hr1
        sum_hr3 += hr3
        sum_k_top1 += k_top1
        n_processed += 1

        if args.per_user_output is not None:
            per_user_records.append({
                "user_id": user_id,
                "rank": rank,
                "ndcg5": ndcg5,
                "ndcg10": ndcg10,
                "hr1": hr1,
                "hr3": hr3,
                "k_top1": k_top1,
                "final_profile_mask": [int(v) for v in final_mask],
                "final_profile_dim_indices": chosen_dim_indices,
                "final_profile_dim_texts": chosen_dim_texts,
                "positive_idx": positive_idx,
                "positive_item": candidate_items[positive_idx],
                "predicted_top1_idx": int(sorted_indices[0].item()),
                "predicted_top1_item": candidate_items[int(sorted_indices[0].item())],
                "ranking": sorted_indices.cpu().tolist(),
                "scores": final_scores.cpu().tolist(),
            })

        if (record_idx + 1) % args.log_every == 0:
            elapsed = time.time() - t0
            speed = (record_idx + 1) / elapsed
            print(
                f"  [{record_idx+1}/{len(records)}] users={n_processed} "
                f"skipped_users={n_skipped} "
                f"NDCG@5={sum_ndcg5/max(n_processed,1):.4f} "
                f"NDCG@10={sum_ndcg10/max(n_processed,1):.4f} "
                f"HR@1={sum_hr1/max(n_processed,1):.3f} "
                f"HR@3={sum_hr3/max(n_processed,1):.3f} "
                f"k_top1={sum_k_top1/max(n_processed,1):.2f} "
                f"speed={speed:.2f} u/s"
            )

    elapsed = time.time() - t0
    print(f"\n[inference] DONE in {elapsed:.1f}s "
          f"({elapsed/max(n_processed,1):.2f}s/user)")
    print(f"[inference] users_processed={n_processed}, "
          f"users_skipped={n_skipped} (reasons: {skip_reasons})")

    metrics = {
        "mask_mode": args.mask_mode,
        "policy_type": args.policy_type,
        "ndcg5": sum_ndcg5 / max(n_processed, 1),
        "ndcg10": sum_ndcg10 / max(n_processed, 1),
        "hr1": sum_hr1 / max(n_processed, 1),
        "hr3": sum_hr3 / max(n_processed, 1),
        "k_top1": sum_k_top1 / max(n_processed, 1),
        "n_users_processed": n_processed,
        "n_users_skipped": n_skipped,
        "skip_reasons": skip_reasons,
        "elapsed_seconds": elapsed,
        "evaluator": "setwise_v2",
        "use_tree": use_tree,
        "n_best_of": (args.n_best_of
                      if args.mask_mode in ("policy", "policy_topn") else None),
        "logit_clip": (args.logit_clip
                       if args.mask_mode in ("policy", "policy_topn") else None),
        "seed": args.seed if args.mask_mode == "policy" else None,
        "random_k": args.random_k if args.mask_mode == "random" else None,
        "checkpoint": (args.checkpoint
                       if args.mask_mode in ("policy", "policy_topn") else None),
    }

    print(f"\n=== TEST METRICS [mask_mode={args.mask_mode}, "
          f"policy={args.policy_type}, evaluator=setwise_v2] ===")
    print(f"  NDCG@5    : {metrics['ndcg5']:.4f}")
    print(f"  NDCG@10   : {metrics['ndcg10']:.4f}")
    print(f"  HR@1      : {metrics['hr1']:.4f}")
    print(f"  HR@3      : {metrics['hr3']:.4f}")
    print(f"  k_top1    : {metrics['k_top1']:.2f}")
    print(f"  n_users   : {metrics['n_users_processed']}")

    if args.output_file:
        out_path = Path(args.output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n[inference] metrics written to {out_path}")

    if args.per_user_output and per_user_records:
        per_path = Path(args.per_user_output)
        per_path.parent.mkdir(parents=True, exist_ok=True)
        with open(per_path, "w") as f:
            for rec in per_user_records:
                f.write(json.dumps(rec) + "\n")
        print(f"[inference] per-user records written to {per_path}")


if __name__ == "__main__":
    main()
