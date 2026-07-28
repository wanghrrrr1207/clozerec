"""GRPO trainer for elementwise dimension-selection policies.
"""
import json
import math
import time
import random
from pathlib import Path

import torch
from torch.optim import AdamW

from .models import UnifiedModel
from .data import GRPODataset, GRPOSample


class GRPOTrainer:

    def __init__(
        self,
        model: UnifiedModel,
        dataset: GRPODataset,
        val_dataset: GRPODataset | None = None,
        # GRPO hyperparams
        B: int = 24,
        lr: float = 1e-4,
        epochs: int = 3,
        clip_eps: float = 0.2,
        batch_size: int = 1,
        n_updates: int = 1,
        kl_coef: float = 0.0,
        # Entropy regularization (sum form)
        entropy_beta_start: float = 0.005,
        entropy_beta_end: float = 0.0,
        # Logit clip annealing (off → on)
        logit_clip_target: float = 0.0,
        # Annealing
        anneal_steps: int | None = None,       # None → use total_steps / 2
        # Sparsity penalty: bilateral hinge
        # R_total = R - lambda * (max(0, K_low - sum_mask) + max(0, sum_mask - K_high))
        # K_low=0 retains the original single-sided hinge (only penalises k > K_high).
        sparsity_lambda: float = 0.05,
        sparsity_K: int = 6,
        sparsity_K_low: int = 0,
        # Best-of-N validation
        n_best_of: int = 16,
        # Logging / saving
        log_every: int = 20,
        save_every: int = 500,
        output_dir: str = "checkpoints/grpo_v4",
        # Validation
        val_every: int = 200,
        val_size: int = 100,
        val_seed: int = 12345,
        patience: int = 8,
        min_steps_before_stop: int = 100,
        use_tree: bool = True,
    ):
        self.model = model
        self.dataset = dataset
        self.val_dataset = val_dataset
        self.B = B
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_updates = n_updates
        self.kl_coef = kl_coef
        self.entropy_beta_start = entropy_beta_start
        self.entropy_beta_end = entropy_beta_end
        self.logit_clip_target = logit_clip_target
        self.sparsity_lambda = sparsity_lambda
        self.sparsity_K = sparsity_K
        self.sparsity_K_low = sparsity_K_low
        self.n_best_of = n_best_of
        self.log_every = log_every
        self.save_every = save_every
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_tree = use_tree
        if not model._letter_ids:
            raise RuntimeError(
                "The evaluator requires letter tokens A-J to each be "
                "single tokens. Verification at model initialization failed."
            )

        # Validation
        self.val_every = val_every
        self.patience = patience
        self.min_steps_before_stop = min_steps_before_stop

        # Anneal schedule baseline
        total_planned_steps = max(1, len(dataset) // batch_size * epochs)
        self.anneal_steps = anneal_steps if anneal_steps is not None else total_planned_steps // 2
        print(f"[trainer] total_planned_steps={total_planned_steps}, "
              f"anneal_steps={self.anneal_steps}")

        # Optimizer
        params = list(model.trainable_parameters())
        if len(params) == 0:
            raise RuntimeError("No trainable parameters!")
        self.optimizer = AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)
        n_trainable = sum(p.numel() for p in params)
        print(f"[trainer] {n_trainable/1e6:.2f}M trainable params, lr={lr}")

        # Validation state
        # 在 _validate 里、跑 best-of-N 之前
        # import torch.nn.functional as F
        # val_users = self.val_dataset.samples[:50]
        # all_logits = []
        # for s in val_users:
        #     out = self.model.policy(
        #         s.user_emb_raw.to(device), s.dim_emb_raw.to(device),
        #         valid_mask=torch.tensor(s.dim_valid, device=device, dtype=torch.float),
        #     )
        #     all_logits.append(out["logits"][0].detach().cpu())
        # L = torch.stack(all_logits)  # (50, 15)
        # Ln = F.normalize(L, dim=-1)
        # sim = Ln @ Ln.t()
        # n = sim.shape[0]
        # off_mean = (sim.sum() - sim.diag().sum()) / (n * (n - 1))
        # print(f"[val] policy logits user-user cos sim: {off_mean:.3f}")
        if val_dataset is not None:
            rng = random.Random(val_seed)
            n = len(val_dataset)
            idxs = list(range(n))
            rng.shuffle(idxs)
            self.val_indices = idxs[:val_size]
            print(f"[trainer] using {len(self.val_indices)} val users "
                  f"(best-of-N={n_best_of})")
        else:
            self.val_indices = []

        self.best_val_ndcg = -1.0
        self.steps_since_improve = 0
        self.early_stop = False

        # Logs
        self.log = {
            "steps": [], "rewards": [], "ndcg_mean": [], "ndcg_max": [],
            "policy_loss": [], "pg_loss": [], "entropy_loss": [],
            "entropy_value": [], "beta": [], "logit_clip": [],
            "avg_k": [], "sparsity_pen": [],
            "val_steps": [], "val_ndcg": [], "val_hr1": [], "val_hr3": [],
            "val_k": [], "val_k_top1": [],
        }

    # =================================================================
    # Annealing schedules
    # =================================================================
    def _current_beta(self, step: int) -> float:
        progress = min(step / self.anneal_steps, 1.0)
        return (
            self.entropy_beta_start
            + (self.entropy_beta_end - self.entropy_beta_start) * progress
        )

    def _current_logit_clip(self) -> float:
        return self.logit_clip_target if self.logit_clip_target > 0 else 0.0

    # =================================================================
    # Helpers
    # =================================================================
    def _get_user_dim_emb(self, sample: GRPOSample) -> tuple[torch.Tensor, torch.Tensor]:
        if sample.user_emb_raw is None or sample.dim_emb_raw is None:
            raise RuntimeError(
                f"Sample for user_id={sample.user_id} has no precomputed "
                "embeddings. Run precompute_embeddings.py first."
            )
        device = self.model.device
        return (sample.user_emb_raw.to(device, non_blocking=True),
                sample.dim_emb_raw.to(device, non_blocking=True))

    def _eval_call(self, sample: GRPOSample, masks: torch.Tensor,
                   cand_items: list, pos_idx: int) -> dict:
        return self.model.eval_setwise_batched_v2(
            dim_texts=sample.dim_texts,
            masks=masks,
            candidate_items=cand_items,
            positive_idx=pos_idx,
            use_tree=self.use_tree,
            user_id=sample.user_id,
        )

    # =================================================================
    # Phase 1: collect rollouts by direct policy sampling
    # =================================================================
    def _collect_rollout(self, sample: GRPOSample) -> dict | None:
        device = self.model.device
        user_emb_raw, dim_emb_raw = self._get_user_dim_emb(sample)
        valid_mask = torch.tensor(
            sample.dim_valid, device=device, dtype=torch.float
        )

        cand_items, pos_idx = sample.candidate_groups[0]

        # ---- Sample B masks directly from policy ----
        # (model in eval mode → dropout off → cleaner old_log_probs snapshot)
        self.model.evaluator_mode()
        with torch.no_grad():
            masks, old_log_probs = self.model.policy.sample(
                user_emb_raw, dim_emb_raw, valid_mask=valid_mask, n_samples=self.B,
            )                                       # masks: (B, n), old_log_probs: (B,)

        # ---- Score all B masks via evaluator (one call, batched) ----
        # The evaluator accepts (B, n_dims) masks and returns
        # scores of shape (B, N_candidates).
        masks_for_eval = masks.to(device, dtype=torch.float)
        result = self._eval_call(sample, masks_for_eval, cand_items, pos_idx)
        ndcg = result["ndcg"].to(device).float()                  # (B,)
        n_eval_calls = self.B

        # ---- Sparsity penalty (bilateral hinge) ----
        # R_total = R_LLM - lambda * [max(0, K_low - sum_mask) + max(0, sum_mask - K_high)]
        # Penalises BOTH too-few-dims (k < K_low) AND too-many-dims (k > K_high).
        # Setting K_low=0 retains the original single-sided behaviour.
        mask_counts = masks.sum(dim=-1)                                          # (B,)
        pen_high = torch.clamp(mask_counts - self.sparsity_K, min=0.0)
        pen_low = torch.clamp(self.sparsity_K_low - mask_counts, min=0.0)
        sparsity_pen = self.sparsity_lambda * (pen_high + pen_low)               # (B,)
        rewards = ndcg - sparsity_pen                                            # adjusted reward

        # Group statistics
        mean_r = rewards.mean()
        std_r = rewards.std()
        range_r = rewards.max() - rewards.min()
        has_signal = (std_r.item() > 0.015) or (range_r.item() > 0.04)

        if has_signal:
            advantage = (rewards - mean_r) / (std_r + 1e-6)
            # Advantage clamp: prevents extreme outliers (e.g. one mask with
            # NDCG=1.0 in a group of mostly NDCG=0.3) from dominating the PG
            # update direction. ±3 is the 99.7% z-score, so anything beyond
            # is almost certainly an outlier.
            advantage = torch.clamp(advantage, -3.0, 3.0)
        else:
            advantage = torch.zeros_like(rewards)

        return {
            "sample": sample,
            "user_emb_raw": user_emb_raw,
            "dim_emb_raw": dim_emb_raw,
            "valid_mask": valid_mask,
            "masks": masks,
            "ndcg": ndcg,                       # raw NDCG (for logging)
            "rewards": rewards,                 # adjusted (NDCG - sparsity_pen)
            "advantage": advantage.detach(),
            "old_log_probs": old_log_probs.detach(),
            "has_signal": has_signal,
            "n_eval_calls": n_eval_calls,
            "sparsity_pen_mean": sparsity_pen.mean().item(),
        }

    # =================================================================
    # Phase 2: policy update — PG + entropy bonus (sum form)
    # =================================================================
    def _update_on_rollouts(self, rollouts: list[dict], step: int) -> dict:
        beta = self._current_beta(step)
        clip_value = self._current_logit_clip()
        # Apply current logit_clip to policy (live update)
        self.model.policy.set_logit_clip(clip_value)

        total_loss = 0.0
        total_pg = 0.0
        total_entropy_term = 0.0
        total_entropy_value = 0.0
        n_steps_done = 0

        for _ in range(self.n_updates):
            self.model.policy_mode()
            self.optimizer.zero_grad()

            active = [r for r in rollouts if r["has_signal"]]
            if not active:
                continue
            scale = 1.0 / len(active)

            for r in active:
                # Forward policy with grad
                out = self.model.policy(
                    r["user_emb_raw"], r["dim_emb_raw"], valid_mask=r["valid_mask"],
                )
                logits = out["logits"][0]                          # (n,)
                valid = r["valid_mask"]                             # (n,)

                masks = r["masks"].float()                          # (B, n)
                probs = torch.sigmoid(logits.float()).clamp(1e-7, 1 - 1e-7)
                log_p1 = torch.log(probs)
                log_p0 = torch.log(1.0 - probs)

                # ---- New log_probs ----
                lp_per = masks * log_p1.unsqueeze(0) + (1 - masks) * log_p0.unsqueeze(0)
                lp_per = lp_per * valid.unsqueeze(0)
                new_log_probs = lp_per.sum(dim=-1)                  # (B,)

                # ---- PPO clipped surrogate ----
                ratio = torch.exp(new_log_probs - r["old_log_probs"])
                clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
                pg_loss = -torch.min(
                    ratio * r["advantage"],
                    clipped * r["advantage"],
                )
                pg_loss = torch.clamp(pg_loss, -10.0, 10.0)
                pg_loss_mean = pg_loss.mean()

                # ---- Entropy bonus (sum form, only over valid dims) ----
                ent_per_dim = -(probs * log_p1 + (1.0 - probs) * log_p0)
                entropy_sum = (ent_per_dim * valid).sum()           # scalar, sum form

                # ---- KL (kept for completeness; default 0) ----
                if self.kl_coef > 0:
                    kl = (r["old_log_probs"] - new_log_probs).mean()
                    pg_term = pg_loss_mean + self.kl_coef * kl
                else:
                    pg_term = pg_loss_mean

                # ---- Total loss: PG - beta * entropy ----
                loss_user = pg_term - beta * entropy_sum

                (loss_user * scale).backward()

                total_loss += loss_user.item() * scale
                total_pg += pg_loss_mean.item() * scale
                total_entropy_term += (beta * entropy_sum.item()) * scale
                total_entropy_value += entropy_sum.item() * scale

                del out, logits, probs, lp_per, loss_user, pg_loss, pg_term

            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.model.trainable_parameters()), max_norm=1.0,
            )
            self.optimizer.step()
            n_steps_done += 1

            # First-5 grad-diag print
            if not hasattr(self, "_grad_diag_count"):
                self._grad_diag_count = 0
            if self._grad_diag_count < 5:
                gn = grad_norm.item() if hasattr(grad_norm, "item") else float(grad_norm)
                print(f"    [grad-diag {self._grad_diag_count+1}/5] "
                      f"grad_norm={gn:.4f} "
                      f"pg={total_pg:.5f} "
                      f"entropy_val={total_entropy_value:.3f} "
                      f"beta={beta:.5f} "
                      f"clip={clip_value:.2f}")
                self._grad_diag_count += 1

        avg = max(1, n_steps_done)
        return {
            "loss": total_loss / avg,
            "pg_loss": total_pg / avg,
            "entropy_term": total_entropy_term / avg,
            "entropy_value": total_entropy_value / avg,
            "beta": beta,
            "clip": clip_value,
        }

    # =================================================================
    # Validation: weighted ensemble over top-N most likely masks
    # =================================================================
    # No leakage: positive_idx is only used at the very end to compute the
    # NDCG metric for reporting. The mask-selection (top-N by likelihood)
    # and the score aggregation (softmax-weighted ensemble) are both
    # computed without seeing positive_idx.
    @torch.no_grad()
    def _evaluate(self) -> dict:
        if not self.val_indices:
            return {}
        self.model.evaluator_mode()
        device = self.model.device

        sum_ndcg10 = 0.0
        sum_hr1 = 0.0
        sum_hr3 = 0.0
        sum_k_top1 = 0.0
        sum_k_weighted = 0.0
        n = 0
        t0 = time.time()

        for idx in self.val_indices:
            sample = self.val_dataset[idx]
            user_emb_raw, dim_emb_raw = self._get_user_dim_emb(sample)
            valid_mask = torch.tensor(
                sample.dim_valid, device=device, dtype=torch.float
            )
            cand_items, pos_idx = sample.candidate_groups[0]

            # ---- Step 1: Top-N most likely masks under the policy ----
            # top_masks, top_log_probs = self.model.policy.top_n_by_likelihood(
            #     user_emb_raw, dim_emb_raw, valid_mask=valid_mask, n=self.n_best_of,
            # )   
            top_masks, top_log_probs = self.model.policy.sample(
            user_emb_raw, dim_emb_raw, valid_mask=valid_mask, n_samples=self.n_best_of,
             )                                                   # (N, n_dims), (N,)                                                # (N, n_dims), (N,)

            # Defensive: force invalid dims to 0 (top_n_by_likelihood already
            # does this, but double-check before passing to evaluator)
            for d in range(self.model.n_dims):
                if not sample.dim_valid[d]:
                    top_masks[:, d] = 0

            # ---- Step 2: ensemble weights = softmax(log_probs) ----
            # No temperature — we trust the policy's own confidence.
            weights = torch.softmax(top_log_probs.float(), dim=0)   # (N,)

            # ---- Step 3: score all candidates under all N masks ----
            # Returns scores: (N_masks, N_candidates) = yes_logit - no_logit
            # Note: positive_idx is passed but only used internally for
            # ranks/ndcg fields which we IGNORE — we recompute below.
            result = self._eval_call(sample, top_masks, cand_items, pos_idx)
            raw_scores = result["scores"].to(device)            # (N, n_candidates)

            # ---- Step 4: weighted ensemble per candidate ----
            #   final_score[j] = sum_i w_i * raw_scores[i, j]
            final_scores = (weights.unsqueeze(-1) * raw_scores).sum(dim=0)   # (n_candidates,)

            # ---- Step 5: rank, NDCG (positive_idx ONLY used here, for reporting) ----
            sorted_indices = torch.argsort(-final_scores)
            rank = (sorted_indices == pos_idx).nonzero(as_tuple=True)[0].item() + 1
            ndcg = 1.0 / math.log2(rank + 1)

            # ---- Diagnostics: k_top1 and k_weighted ----
            mask_sums = top_masks.sum(dim=-1).float()           # (N,)
            k_top1 = float(mask_sums[0].item())                  # top-1 by likelihood
            k_weighted = float((weights * mask_sums).sum().item())

            sum_ndcg10 += ndcg
            sum_hr1 += 1.0 if rank == 1 else 0.0
            sum_hr3 += 1.0 if rank <= 3 else 0.0
            sum_k_top1 += k_top1
            sum_k_weighted += k_weighted
            n += 1

        elapsed = time.time() - t0
        return {
            "ndcg10": sum_ndcg10 / max(n, 1),
            "hr1": sum_hr1 / max(n, 1),
            "hr3": sum_hr3 / max(n, 1),
            "k_top1": sum_k_top1 / max(n, 1),
            "k_weighted": sum_k_weighted / max(n, 1),
            "n": n,
            "elapsed": elapsed,
        }

    # =================================================================
    # Save / restore checkpoints
    # =================================================================
    def _save_best(self, step: int, metrics: dict):
        path = self.output_dir / "best"
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": self.model.policy.state_dict()}, path / "policy.pt")
        with open(path / "val_metrics.json", "w") as f:
            json.dump({"step": step, **metrics}, f, indent=2)

    def _save(self, step: int, final: bool = False):
        name = "final" if final else f"step_{step}"
        path = self.output_dir / name
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": self.model.policy.state_dict()}, path / "policy.pt")
        torch.save(self.optimizer.state_dict(), path / "optimizer.pt")
        print(f"  Checkpoint: {path}")

    def _maybe_save_log(self):
        with open(self.output_dir / "log.json", "w") as f:
            json.dump(self.log, f, indent=2)

    # =================================================================
    # Main loop
    # =================================================================
    def train(self):
        global_step = 0
        accum = self._fresh_accum()
        start = time.time()

        for epoch in range(self.epochs):
            print(f"\n[Epoch {epoch+1}/{self.epochs}]")
            indices = list(range(len(self.dataset)))
            random.Random(epoch).shuffle(indices)

            for batch_start in range(0, len(indices), self.batch_size):
                if self.early_stop:
                    print("[early-stop] triggered, breaking out")
                    break

                rollouts = []
                for i in indices[batch_start:batch_start + self.batch_size]:
                    sample = self.dataset[i]
                    r = self._collect_rollout(sample)
                    if r is not None:
                        rollouts.append(r)

                if not rollouts:
                    continue

                global_step += 1

                update_metrics = self._update_on_rollouts(rollouts, global_step)

                for r in rollouts:
                    accum["loss"] += update_metrics["loss"]
                    accum["pg_loss"] += update_metrics["pg_loss"]
                    accum["entropy_term"] += update_metrics["entropy_term"]
                    accum["entropy_value"] += update_metrics["entropy_value"]
                    accum["beta"] += update_metrics["beta"]
                    accum["clip"] += update_metrics["clip"]
                    accum["reward"] += r["rewards"].mean().item()
                    accum["ndcg_mean"] += r["ndcg"].mean().item()
                    accum["ndcg_max"] += r["ndcg"].max().item()
                    accum["ndcg_min"] += r["ndcg"].min().item()
                    accum["ndcg_std"] += r["ndcg"].std().item()
                    accum["avg_k"] += r["masks"].sum(dim=-1).mean().item()
                    accum["sparsity_pen"] += r["sparsity_pen_mean"]
                    accum["n_eval_calls"] += r["n_eval_calls"]
                    accum["n_signal"] += (1 if r["has_signal"] else 0)
                    accum["count"] += 1

                if global_step % self.log_every == 0 and accum["count"] > 0:
                    n = accum["count"]
                    elapsed = time.time() - start
                    print(
                        f"  [{epoch+1}/{self.epochs}] step {global_step} | "
                        f"loss={accum['loss']/n:.4f} "
                        f"pg={accum['pg_loss']/n:.5f} "
                        f"ent_val={accum['entropy_value']/n:.3f} "
                        f"ent_term={accum['entropy_term']/n:.5f} "
                        f"beta={accum['beta']/n:.5f} "
                        f"clip={accum['clip']/n:.1f} "
                        f"ndcg_mean={accum['ndcg_mean']/n:.3f} "
                        f"ndcg_max={accum['ndcg_max']/n:.3f} "
                        f"ndcg_std={accum['ndcg_std']/n:.3f} "
                        f"k={accum['avg_k']/n:.1f} "
                        f"sp_pen={accum['sparsity_pen']/n:.3f} "
                        f"signal={accum['n_signal']}/{n} "
                        f"| {elapsed:.1f}s ({elapsed/n:.1f}s/user)"
                    )
                    self.log["steps"].append(global_step)
                    self.log["rewards"].append(accum["reward"] / n)
                    self.log["ndcg_mean"].append(accum["ndcg_mean"] / n)
                    self.log["ndcg_max"].append(accum["ndcg_max"] / n)
                    self.log["policy_loss"].append(accum["loss"] / n)
                    self.log["pg_loss"].append(accum["pg_loss"] / n)
                    self.log["entropy_loss"].append(accum["entropy_term"] / n)
                    self.log["entropy_value"].append(accum["entropy_value"] / n)
                    self.log["beta"].append(accum["beta"] / n)
                    self.log["logit_clip"].append(accum["clip"] / n)
                    self.log["avg_k"].append(accum["avg_k"] / n)
                    self.log["sparsity_pen"].append(accum["sparsity_pen"] / n)

                    accum = self._fresh_accum()
                    start = time.time()

                if (
                    self.val_dataset is not None
                    and self.val_every > 0
                    and global_step % self.val_every == 0
                ):
                    val_metrics = self._evaluate()
                    if val_metrics:
                        print(
                            f"  [VAL step {global_step}] "
                            f"NDCG@10={val_metrics['ndcg10']:.3f} "
                            f"HR@1={val_metrics['hr1']:.3f} "
                            f"HR@3={val_metrics['hr3']:.3f} "
                            f"k_top1={val_metrics['k_top1']:.1f} "
                            f"k_weighted={val_metrics['k_weighted']:.2f} "
                            f"(n={val_metrics['n']}, {val_metrics['elapsed']:.1f}s, "
                            f"ensemble of {self.n_best_of})"
                        )
                        self.log["val_steps"].append(global_step)
                        self.log["val_ndcg"].append(val_metrics["ndcg10"])
                        self.log["val_hr1"].append(val_metrics["hr1"])
                        self.log["val_hr3"].append(val_metrics["hr3"])
                        self.log["val_k"].append(val_metrics["k_weighted"])
                        self.log["val_k_top1"].append(val_metrics["k_top1"])

                        if val_metrics["ndcg10"] > self.best_val_ndcg:
                            self.best_val_ndcg = val_metrics["ndcg10"]
                            self.steps_since_improve = 0
                            self._save_best(global_step, val_metrics)
                            print(f"  ★ new best val NDCG@10={self.best_val_ndcg:.3f}")
                        else:
                            self.steps_since_improve += 1
                            if (
                                self.steps_since_improve >= self.patience
                                and global_step >= self.min_steps_before_stop
                            ):
                                print(f"  early stop: {self.steps_since_improve} val steps without improve")
                                self.early_stop = True

                    self._maybe_save_log()

                if self.save_every > 0 and global_step % self.save_every == 0:
                    self._save(global_step)
                    self._maybe_save_log()

            if self.early_stop:
                break

        self._save(global_step, final=True)
        self._maybe_save_log()
        print(f"\n[done] best val NDCG@10 = {self.best_val_ndcg:.4f}")

    @staticmethod
    def _fresh_accum() -> dict:
        return {
            "loss": 0.0, "pg_loss": 0.0, "entropy_term": 0.0,
            "entropy_value": 0.0, "beta": 0.0, "clip": 0.0,
            "reward": 0.0, "ndcg_mean": 0.0, "ndcg_max": 0.0,
            "ndcg_min": 0.0, "ndcg_std": 0.0, "avg_k": 0.0,
            "sparsity_pen": 0.0, "n_eval_calls": 0,
            "n_signal": 0, "count": 0,
        }
