"""Frozen Qwen ranker with an elementwise dimension-selection policy."""
import math
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .policy import ElementwiseMLPPolicy, ElementwiseTransformerPolicy


DOMAIN_TERMS = {
    "movielens": {
        "item_noun": "movie",
        "popularity": "movie popularity",
    },
    "amazon_books": {
        "item_noun": "book",
        "popularity": "book popularity",
    },
}


# =====================================================================
# Unified model: frozen Qwen evaluator + elementwise policy
# =====================================================================
class UnifiedModel(nn.Module):
    """
    Wrap a frozen Qwen evaluator and one of the two elementwise policies.

    There is NO LoRA. The base LLM is fully frozen and serves only the
    evaluator's per-mask candidate scoring. User and dim embeddings used
    by the policy are precomputed offline (see precompute_embeddings.py)
    and passed directly to the selected policy.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B-Instruct-2507",
        n_dims: int = 15,
        # ----- Policy hyperparams (transformer or MLP) -----
        policy_type: str = "elementwise",
        d_model: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        logit_clip: float = 0.0,
        device: str = "cuda",
        domain: str = "movielens",
    ):
        super().__init__()
        self.n_dims = n_dims
        self.device = device
        if domain not in DOMAIN_TERMS:
            raise ValueError(
                f"Unknown domain={domain!r}. Expected one of {sorted(DOMAIN_TERMS)}."
            )
        self.domain_terms = DOMAIN_TERMS[domain]

        # ---- Tokenizer + base LLM (frozen, evaluator only) ----
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        # FREEZE the base LLM completely. No LoRA, no fine-tuning.
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        hidden_size = self.model.config.hidden_size

        if policy_type not in ("elementwise", "elementwise_mlp"):
            raise ValueError(
                "policy_type must be 'elementwise' or 'elementwise_mlp', "
                f"got {policy_type!r}"
            )
        policy_cls = (
            ElementwiseTransformerPolicy
            if policy_type == "elementwise"
            else ElementwiseMLPPolicy
        )
        
        print(f"[model] policy_type = {policy_type} ({policy_cls.__name__})")
        policy_kwargs = dict(
            qwen_hidden_size=hidden_size,
            n_dims=n_dims,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
            logit_clip=logit_clip,
        )
        self.policy = policy_cls(**policy_kwargs)

        # ---- Verify evaluator label tokens ----
        # Candidate scoring labels candidates A-J and reads logits at the
        # corresponding positions. Each ' A' through ' J' MUST be a single
        # token in the tokenizer's vocabulary.
        # and an error is raised when the user requests it.
        self._letter_ids: list[int] = []
        bad_letters: list[tuple[str, list[int]]] = []
        for letter in "ABCDEFGHIJ":
            ids = self.tokenizer.encode(f" {letter}", add_special_tokens=False)
            if len(ids) == 1:
                self._letter_ids.append(ids[0])
            else:
                bad_letters.append((letter, ids))

        if bad_letters:
            self._letter_ids = []
            print(
                f"[evaluator] WARNING: ranking unavailable. "
                f"Letters that don't tokenize to a single token: "
                f"{[(l, ids) for l, ids in bad_letters]}"
            )
        else:
            print(f"[evaluator] letter token IDs verified: A-J → {self._letter_ids}")

        # Print parameter count summary
        n_pol = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        print(f"[UnifiedModel] policy trainable params: {n_pol/1e6:.2f}M | "
              "base LLM frozen")

    def to(self, device):
        self.device = device if isinstance(device, str) else str(device)
        self.model = self.model.to(device)
        self.policy = self.policy.to(device)
        return self

    # ---- mode switching ----
    # The base LLM always stays frozen and in evaluation mode.
    def policy_mode(self):
        self.policy.train()
        # base LLM stays frozen+eval
        self.model.eval()

    def evaluator_mode(self):
        self.policy.eval()
        self.model.eval()

    def _forward_full_batched(self, full_texts: list[str]):
        device = self.device
        old_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(
                full_texts, return_tensors="pt",
                padding=True, truncation=True, max_length=2048,
                add_special_tokens=True,
            ).to(device)
        finally:
            self.tokenizer.padding_side = old_padding

        attn = enc["attention_mask"]
        # Real tokens of row i should get positions [0, n_real_i)
        # PAD positions get placeholder (1).
        cumsum = attn.long().cumsum(dim=-1) - 1
        position_ids = torch.where(
            attn == 1, cumsum, torch.ones_like(cumsum),
        )

        outputs = self.model(
            input_ids=enc["input_ids"],
            attention_mask=attn,
            position_ids=position_ids,
            use_cache=False,
        )
        return outputs.logits, enc["input_ids"], enc["attention_mask"]

    # ----------------------------------------------------------------
    # Tree attention helpers (DynamicCache-based, transformers >= 4.36)
    # ----------------------------------------------------------------
    def _forward_prefix_kv(self, prefix_text: str, parent_kv=None,
                            parent_len: int = 0):
        device = self.device
        inputs = self.tokenizer(
            prefix_text, return_tensors="pt",
            truncation=True, max_length=512,
            add_special_tokens=(parent_kv is None),
        ).to(device)
        prefix_len = inputs["input_ids"].shape[1]

        if parent_kv is not None:
            # Continuing from a parent prefix
            position_ids = torch.arange(
                parent_len, parent_len + prefix_len, device=device
            ).unsqueeze(0)
            cache_position = torch.arange(
                parent_len, parent_len + prefix_len, device=device
            )
            full_attn = torch.ones(
                1, parent_len + prefix_len, device=device, dtype=torch.long
            )
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=full_attn,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=parent_kv,
                use_cache=True,
            )
        else:
            cache_position = torch.arange(prefix_len, device=device)
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                cache_position=cache_position,
                use_cache=True,
            )

        return outputs.past_key_values, parent_len + prefix_len, prefix_len

    def _expand_kv_to_batch(self, kv_cache, repeats: int):
        # Path 1 (preferred, works on HF 4.36+ including 5.x): official method
        if hasattr(kv_cache, "batch_repeat_interleave"):
            kv_cache.batch_repeat_interleave(repeats)
            return kv_cache

        # Path 2: legacy tuple-of-tuples (transformers < 4.36)
        if isinstance(kv_cache, tuple):
            new_kv = []
            for layer_kv in kv_cache:
                k, v = layer_kv
                k_b = k.expand(repeats, *k.shape[1:]).contiguous()
                v_b = v.expand(repeats, *v.shape[1:]).contiguous()
                new_kv.append((k_b, v_b))
            return tuple(new_kv)

        raise RuntimeError(
            f"Unknown KV cache type: {type(kv_cache).__name__}. "
            f"This implementation needs transformers>=4.36 for DynamicCache or "
            f"transformers<4.36 for tuple-of-tuples cache."
        )

    def _clone_kv(self, kv_cache):
        # Tuple cache: shallow copy of tuple, deep copy of tensors
        if isinstance(kv_cache, tuple):
            return tuple(
                (k.clone(), v.clone()) for k, v in kv_cache
            )

        # DynamicCache (any version): deepcopy is the safe path
        # The cache class implements __deepcopy__ since it contains tensors
        # and torch tensors deepcopy correctly.
        import copy
        try:
            return copy.deepcopy(kv_cache)
        except Exception as e:
            raise RuntimeError(
                f"Failed to deepcopy KV cache of type {type(kv_cache).__name__}: {e}. "
                "If you're on transformers 5.x, this should work — please file a bug."
            )

    def _forward_suffixes_with_kv(self, suffix_texts: list[str],
                                    parent_kv_batch_n, parent_len: int):
        device = self.device
        N = len(suffix_texts)

        # LEFT-pad suffixes so the LAST real token aligns at column -1.
        old_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            enc = self.tokenizer(
                suffix_texts, return_tensors="pt",
                padding=True, truncation=True, max_length=512,
                add_special_tokens=False,
            ).to(device)
        finally:
            self.tokenizer.padding_side = old_padding

        suffix_ids = enc["input_ids"]               # (N, L_s)
        suffix_attn = enc["attention_mask"]         # (N, L_s); 0 for PAD, 1 for real
        L_s = suffix_ids.shape[1]

        # ---- Per-row position_ids (CRITICAL for correctness) ----
        # For each row, count its left padding, then real tokens get
        # positions [parent_len, parent_len + n_real). PAD positions
        # get a placeholder (1) — they're masked out by attention_mask.
        # We use cumulative-sum trick to do this vectorized.
        #   suffix_attn:        [0,0,0,1,1,1,1,1]
        #   cumsum-1:           [-1,-1,-1, 0, 1, 2, 3, 4]
        #   real positions:     parent_len + cumsum-1 (where attn==1)
        #   pad positions:      1 (placeholder, masked anyway)
        cumsum = suffix_attn.long().cumsum(dim=-1) - 1  # (N, L_s)
        position_ids = torch.where(
            suffix_attn == 1,
            cumsum + parent_len,
            torch.ones_like(cumsum),  # placeholder for PAD
        )

        # ---- cache_position: 1-D, what column in cache to write/read ----
        # Since we set use_cache=False, this is only used to compute
        # attention. We use the maximum row's range.
        # NOTE: in HF 5.x, cache_position is per-token-position, 1-D.
        cache_position = torch.arange(
            parent_len, parent_len + L_s, device=device
        )

        # Full attention mask: parent (all 1s) ⊕ suffix (real attn)
        parent_attn = torch.ones(N, parent_len, device=device, dtype=torch.long)
        full_attn = torch.cat([parent_attn, suffix_attn], dim=1)

        outputs = self.model(
            input_ids=suffix_ids,
            attention_mask=full_attn,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=parent_kv_batch_n,
            use_cache=False,
        )
        # Last token's logits are at column -1 for every row (left-padded suffix)
        last_logits = outputs.logits[:, -1, :]      # (N, V)
        return last_logits

    # =================================================================
    # Shared prompt components for the v2 evaluator
    # =================================================================
    def _system_prompt_setwise(self) -> str:
        noun = self.domain_terms["item_noun"]
        popularity = self.domain_terms["popularity"]
        return (
            f"Choose the candidate {noun} that best matches the preferences. "
            f"Ignore {popularity}."
        )

    def _build_candidates_text(self, candidate_items: list[str]) -> str:
        lines = ["Candidates:"]
        for i, item in enumerate(candidate_items):
            letter = chr(ord("A") + i)
            lines.append(f"{letter}. {item}")
        return "\n".join(lines) + "\n"

    # =================================================================
    # V2 evaluator: per-dimension KV cache
    # =================================================================
    # KEY IDEA
    # --------
    # Each dimension is forwarded once per user (conditioned on the
    # shared system+candidates prefix), producing a "dim KV bank" of n_dims
    # independent KV slices. For each mask we then concatenate the prefix KV
    # with the selected dims' KVs (no recomputation), plus a final TAIL
    # forward, to read the A-J letter logits.
    #
    # TREE STRUCTURE (use_tree=True)
    # ------------------------------
    #   Level 1 [SYSTEM]               — batch=1, once per user
    #   Level 2 [CANDIDATES]           — batch=1, once per user
    #   ──────────────────────────────── prefix_kv (frozen across all masks)
    #   Level 3 [dim_d encoding]       — BATCHED across all n_dims dims in
    #                                    ONE forward (batch=n_dims). Every
    #                                    row is conditioned on the same
    #                                    prefix_kv (expanded to batch=n_dims)
    #                                    and starts at position prefix_len.
    #                                    Dim texts are right-padded; pad
    #                                    tokens are masked out of attention.
    #                                    The KVs we keep for each dim are
    #                                    the ones at its REAL token positions
    #                                    (pad KV are discarded by the per-row
    #                                    "real-length" bookkeeping).
    #   ──────────────────────────────── dim_kv_bank[0..n_dims-1] (frozen)
    #   Level 4 [tail]                 — BATCHED across all B masks in ONE
    #                                    forward (batch=B). For each mask we
    #                                    build a combined KV by concatenating
    #                                    prefix + the selected dims' KVs.
    #                                    Different masks have different
    #                                    combined-KV lengths, so we LEFT-pad
    #                                    the KV in the sequence dimension up
    #                                    to max_kv_len across the B rows,
    #                                    using an attention_mask to make the
    #                                    pad invisible. All selected dims
    #                                    keep their ORIGINAL position ids
    #                                    (every dim was encoded starting at
    #                                    prefix_len), so dims are positionally
    #                                    parallel; the tail position starts at
    #                                    (prefix_len + max active dim_len for
    #                                    this row), making the tail causally
    #                                    after every selected dim per-row.
    #
    # Dimensions are encoded independently; the tail aggregates them.
    # =================================================================

    def _build_dim_entry_setwise_v2(self, dim_text: str) -> str:
        return f"\n- {dim_text}"

    SETWISE_HEADER_V2 = "\n\nPreferences:"
    SETWISE_TAIL_V2 = "\nAnswer with one letter (A-J): "

    # ----------------------------------------------------------------
    # Level 3: BATCHED dim encoding
    # ----------------------------------------------------------------
    def _forward_dim_kv_bank_batched(
        self, prefix_kv, prefix_len: int, dim_texts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        device = self.device

        # Build the dim text fragments and tokenise (right-pad).
        texts = [self._build_dim_entry_setwise_v2(t) for t in dim_texts]
        n_dims = len(texts)
        old_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            enc = self.tokenizer(
                texts, return_tensors="pt",
                padding=True, truncation=True, max_length=128,
                add_special_tokens=False,
            ).to(device)
        finally:
            self.tokenizer.padding_side = old_padding

        dim_ids = enc["input_ids"]              # (n_dims, L_d_max)
        dim_attn = enc["attention_mask"]        # (n_dims, L_d_max); 0=pad, 1=real
        L_d_max = dim_ids.shape[1]
        dim_lens = dim_attn.sum(dim=-1).tolist()

        # Expand prefix_kv from batch=1 to batch=n_dims. We need an
        # independent copy because the forward will append to it
        # internally (we then discard the prefix portion).
        prefix_kv_exp = self._clone_kv(prefix_kv)
        prefix_kv_exp = self._expand_kv_to_batch(prefix_kv_exp, n_dims)

        # Position ids: every row's REAL tokens start at prefix_len.
        # Right padding means PAD tokens are at the END of the row, so
        # we just assign positions prefix_len + [0, 1, ..., L_d_max-1]
        # uniformly and rely on attention_mask=0 to neutralise pads.
        position_ids = torch.arange(
            prefix_len, prefix_len + L_d_max, device=device
        ).unsqueeze(0).expand(n_dims, -1)

        cache_position = torch.arange(
            prefix_len, prefix_len + L_d_max, device=device,
        )

        # Full attention mask: row-wise (prefix part = all 1s, dim part =
        # dim_attn (real or pad)).
        prefix_attn = torch.ones(
            n_dims, prefix_len, device=device, dtype=torch.long
        )
        full_attn = torch.cat([prefix_attn, dim_attn], dim=1)  # (n_dims, prefix_len + L_d_max)

        outputs = self.model(
            input_ids=dim_ids,
            attention_mask=full_attn,
            position_ids=position_ids,
            cache_position=cache_position,
            past_key_values=prefix_kv_exp,
            use_cache=True,
        )

        # Extract the dim portion of the returned cache. For every layer we
        # take K[:, :, prefix_len:, :] and V[:, :, prefix_len:, :], giving
        # shape (n_dims, n_heads, L_d_max, head_dim) per layer.
        out_kv = outputs.past_key_values
        layered_K, layered_V = self._extract_layered_kv_after(out_kv, prefix_len)

        del prefix_kv_exp, out_kv
        return layered_K, layered_V, dim_lens

    def _extract_layered_kv_after(self, kv_cache, drop_first_n: int):
        layered_K, layered_V = [], []
        if isinstance(kv_cache, tuple):
            for k, v in kv_cache:
                layered_K.append(k[..., drop_first_n:, :].contiguous())
                layered_V.append(v[..., drop_first_n:, :].contiguous())
            return layered_K, layered_V
        # DynamicCache layouts
        if hasattr(kv_cache, "layers") and kv_cache.layers:
            for layer in kv_cache.layers:
                layered_K.append(layer.keys[..., drop_first_n:, :].contiguous())
                layered_V.append(layer.values[..., drop_first_n:, :].contiguous())
            return layered_K, layered_V
        if hasattr(kv_cache, "key_cache") and kv_cache.key_cache:
            for i in range(len(kv_cache.key_cache)):
                layered_K.append(kv_cache.key_cache[i][..., drop_first_n:, :].contiguous())
                layered_V.append(kv_cache.value_cache[i][..., drop_first_n:, :].contiguous())
            return layered_K, layered_V
        raise RuntimeError(
            f"Unsupported KV cache layout (type={type(kv_cache).__name__})."
        )

    def _extract_prefix_per_layer(self, prefix_kv):
        if isinstance(prefix_kv, tuple):
            return ([k for k, _ in prefix_kv],
                    [v for _, v in prefix_kv])
        if hasattr(prefix_kv, "layers") and prefix_kv.layers:
            return ([layer.keys for layer in prefix_kv.layers],
                    [layer.values for layer in prefix_kv.layers])
        if hasattr(prefix_kv, "key_cache") and prefix_kv.key_cache:
            return (list(prefix_kv.key_cache), list(prefix_kv.value_cache))
        raise RuntimeError(
            f"Unsupported prefix_kv layout (type={type(prefix_kv).__name__})."
        )

    # ----------------------------------------------------------------
    # Level 4: BATCHED per-mask tail forward
    # ----------------------------------------------------------------
    def _batched_tail_forward_v2(
        self,
        prefix_K_layers, prefix_V_layers,         # each: (1, H, prefix_len, D)
        dim_K_layers, dim_V_layers,               # each: (n_dims, H, L_d_max, D)
        prefix_len: int,
        dim_lens: list[int],                      # real (unpadded) dim token counts
        masks_list: list[list[float]],            # (B, n_dims)
        tail_text: str,
    ) -> torch.Tensor:
        device = self.device
        n_layers = len(prefix_K_layers)
        n_heads = prefix_K_layers[0].shape[1]
        head_dim = prefix_K_layers[0].shape[3]
        n_dims_total = dim_K_layers[0].shape[0]
        L_d_max = dim_K_layers[0].shape[2]
        B = len(masks_list)

        # ---- Per-row bookkeeping ----
        # For each mask b, compute:
        #   active_idx[b]    : list of selected dim indices (in mask order)
        #   active_lens[b]   : list of dim_lens for those selected dims
        #   sum_active[b]    : sum of active_lens[b] = total dim KV length for row b
        #   max_active[b]    : max of active_lens[b] (for tail position offset)
        #   row_kv_len[b]    : prefix_len + sum_active[b] = total real KV length
        active_idx_list: list[list[int]] = []
        active_lens_list: list[list[int]] = []
        sum_active = []
        max_active = []
        row_kv_len = []
        for b in range(B):
            mask_b = masks_list[b]
            idx = [d for d in range(n_dims_total) if mask_b[d] > 0.5]
            if not idx:
                # Empty mask — we'll handle these separately (zero logits).
                active_idx_list.append([])
                active_lens_list.append([])
                sum_active.append(0)
                max_active.append(0)
                row_kv_len.append(prefix_len)
                continue
            lens = [dim_lens[d] for d in idx]
            active_idx_list.append(idx)
            active_lens_list.append(lens)
            sum_active.append(sum(lens))
            max_active.append(max(lens))
            row_kv_len.append(prefix_len + sum(lens))

        max_kv_len = max(row_kv_len)

        # ---- Build per-layer combined K, V tensors of shape
        #      (B, H, max_kv_len, D), left-padded with zeros. ----
        # We assemble in NumPy/Torch index space: for row b, the "real" KV
        # of length row_kv_len[b] sits in columns [max_kv_len - row_kv_len[b],
        # max_kv_len). Pad columns at the LEFT.

        combined_K_layers = []
        combined_V_layers = []
        # For attention masking and position offsets later, also record
        # per-row pad amount = max_kv_len - row_kv_len[b].
        pad_amt = [max_kv_len - row_kv_len[b] for b in range(B)]

        for layer_idx in range(n_layers):
            pK = prefix_K_layers[layer_idx]   # (1, H, prefix_len, D)
            pV = prefix_V_layers[layer_idx]
            dK_all = dim_K_layers[layer_idx]  # (n_dims_total, H, L_d_max, D)
            dV_all = dim_V_layers[layer_idx]

            combined_K = torch.zeros(
                B, n_heads, max_kv_len, head_dim,
                device=device, dtype=pK.dtype,
            )
            combined_V = torch.zeros(
                B, n_heads, max_kv_len, head_dim,
                device=device, dtype=pV.dtype,
            )

            for b in range(B):
                # Fill in prefix (always the same for every row).
                start = pad_amt[b]
                combined_K[b, :, start:start + prefix_len, :] = pK[0]
                combined_V[b, :, start:start + prefix_len, :] = pV[0]
                # Now fill in each selected dim's KV (only the REAL tokens).
                pos = start + prefix_len
                for d, L_d in zip(active_idx_list[b], active_lens_list[b]):
                    combined_K[b, :, pos:pos + L_d, :] = dK_all[d, :, :L_d, :]
                    combined_V[b, :, pos:pos + L_d, :] = dV_all[d, :, :L_d, :]
                    pos += L_d

            combined_K_layers.append(combined_K)
            combined_V_layers.append(combined_V)

        # ---- Build a DynamicCache from these per-layer tensors. ----
        from transformers import DynamicCache
        past_kv = DynamicCache()
        for layer_idx in range(n_layers):
            past_kv.update(
                combined_K_layers[layer_idx],
                combined_V_layers[layer_idx],
                layer_idx,
            )

        # ---- Tokenise the tail. LEFT-pad so last real token is at col -1. ----
        # (All rows share the SAME tail text so there's no actual padding
        # variability, but we keep left-padding behaviour for consistency.)
        old_padding = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        try:
            tail_enc = self.tokenizer(
                [tail_text] * B, return_tensors="pt",
                padding=True, truncation=True, max_length=64,
                add_special_tokens=False,
            ).to(device)
        finally:
            self.tokenizer.padding_side = old_padding

        tail_ids = tail_enc["input_ids"]            # (B, L_t)
        tail_attn = tail_enc["attention_mask"]      # (B, L_t)
        L_t = tail_ids.shape[1]

        # ---- Per-row position ids for the tail. ----
        # The tail row b starts at position (prefix_len + max_active[b]) and
        # runs for L_t tokens. We construct (B, L_t) directly.
        tail_start = torch.tensor(
            [prefix_len + max_active[b] for b in range(B)],
            device=device, dtype=torch.long,
        ).unsqueeze(1)                              # (B, 1)
        tail_offsets = torch.arange(L_t, device=device).unsqueeze(0)  # (1, L_t)
        tail_position_ids = tail_start + tail_offsets                # (B, L_t)

        # ---- Build attention_mask spanning (KV side + tail). ----
        # KV side: 1 over real columns, 0 over the left-pad columns.
        kv_attn_rows = []
        for b in range(B):
            row = torch.zeros(max_kv_len, device=device, dtype=torch.long)
            row[pad_amt[b]:] = 1
            kv_attn_rows.append(row)
        kv_attn = torch.stack(kv_attn_rows, dim=0)   # (B, max_kv_len)
        full_attn = torch.cat([kv_attn, tail_attn], dim=1)  # (B, max_kv_len + L_t)

        # ---- cache_position for the tail tokens. ----
        # Each row's tail KV would (logically) be written at columns
        # [row_kv_len[b], row_kv_len[b] + L_t). Since rows differ, but we
        # set use_cache=False below, cache_position just needs to be valid
        # for the model's internal attention setup. We use a 1-D tensor of
        # the maximum range, which works in HF 5.x.
        cache_position = torch.arange(
            max_kv_len, max_kv_len + L_t, device=device,
        )

        outputs = self.model(
            input_ids=tail_ids,
            attention_mask=full_attn,
            position_ids=tail_position_ids,
            cache_position=cache_position,
            past_key_values=past_kv,
            use_cache=False,
        )
        # Last real tail token is at column -1 (left-padded tail, but L_t
        # is the same across rows so col -1 is always real).
        return outputs.logits[:, -1, :]              # (B, V)

    # ----------------------------------------------------------------
    # Top-level v2 entrypoint
    # ----------------------------------------------------------------
    @torch.no_grad()
    def eval_setwise_batched_v2(
        self,
        dim_texts: list[str],
        masks: torch.Tensor,                  # (B, n_dims) float
        candidate_items: list[str],
        positive_idx: int,
        use_tree: bool = True,
        user_id: str | None = None,           # for deterministic candidate shuffle
    ) -> dict:
        if not self._letter_ids:
            raise RuntimeError(
                "Setwise v2 requires letter tokens A-J to each be a single "
                "token; verification at __init__ failed."
            )

        B = masks.shape[0]
        N = len(candidate_items)
        if N > 10:
            raise ValueError(
                f"Setwise v2 supports up to 10 candidates (letters A-J). "
                f"Got N={N}."
            )

        device = self.device
        masks_list = masks.cpu().tolist()

        # ---- Deterministic candidate shuffle ----
        import random as _random
        seed_val = int(hash(user_id) % (2**31)) if user_id is not None else 0
        rng = _random.Random(seed_val)
        perm = list(range(N))
        rng.shuffle(perm)
        shuffled_items = [candidate_items[p] for p in perm]
        inv_perm = [0] * N
        for shuf_i, orig_i in enumerate(perm):
            inv_perm[shuf_i] = orig_i

        # ---------- FALLBACK PATH (use_tree=False) ----------
        # Build full prompts per mask, forward batched, and read letter logits.
        if not use_tree:
            full_prompts = []
            for b in range(B):
                mask_b = masks_list[b]
                active_texts = [
                    dim_texts[d] for d in range(len(dim_texts)) if mask_b[d] > 0.5
                ]
                if not active_texts:
                    body = "None."
                else:
                    body = "\n".join(f"- {t}" for t in active_texts)
                dim_block = f"\nPreferences:\n{body}\n"
                full_prompts.append(
                    self._system_prompt_setwise() + "\n\n"
                    + self._build_candidates_text(shuffled_items)
                    + dim_block + self.SETWISE_TAIL_V2
                )
            last_logits, _, _ = self._forward_full_batched(full_prompts)
            last_logits = last_logits[:, -1, :]      # (B, V)
            return self._finalise_setwise_scores(
                last_logits, N, B, inv_perm, positive_idx,
            )

        # ---------- TREE PATH ----------
        # Level 1+2: prefix = [SYS] + [CAND] + [HEADER_V2]. batch=1, ONE forward.
        system_text = self._system_prompt_setwise()
        sys_kv, sys_len, _ = self._forward_prefix_kv(system_text)
        cand_text = "\n\n" + self._build_candidates_text(shuffled_items) \
                    + self.SETWISE_HEADER_V2
        prefix_kv, prefix_len, _ = self._forward_prefix_kv(
            cand_text, parent_kv=sys_kv, parent_len=sys_len,
        )
        del sys_kv

        # Extract per-layer prefix KV (still batch=1) for later concat.
        prefix_K_layers, prefix_V_layers = self._extract_prefix_per_layer(prefix_kv)

        # Level 3: BATCHED dim KV bank — ONE forward, batch=n_dims.
        dim_K_layers, dim_V_layers, dim_lens = self._forward_dim_kv_bank_batched(
            prefix_kv, prefix_len, dim_texts,
        )

        # Free the source prefix cache (we have layered copies now).
        del prefix_kv

        # Level 4: BATCHED tail forward — ONE forward, batch=B.
        # But first, handle empty masks specially: rows with no active dim
        # get zero letter logits (→ tied scores → NDCG = 1/log2(N+1) on
        # average.
        non_empty_b = [b for b in range(B) if any(m > 0.5 for m in masks_list[b])]

        if not non_empty_b:
            # Every mask is empty — return zero scores for all.
            last_logits = torch.zeros(
                B, self.model.config.vocab_size,
                device=device, dtype=torch.float32,
            )
            return self._finalise_setwise_scores(
                last_logits, N, B, inv_perm, positive_idx,
            )

        # Run the batched tail forward for non-empty masks only.
        ne_masks = [masks_list[b] for b in non_empty_b]
        ne_logits = self._batched_tail_forward_v2(
            prefix_K_layers, prefix_V_layers,
            dim_K_layers, dim_V_layers,
            prefix_len=prefix_len,
            dim_lens=dim_lens,
            masks_list=ne_masks,
            tail_text=self.SETWISE_TAIL_V2,
        )                                            # (n_nonempty, V)

        # Stitch back: zero-rows for empty masks, ne_logits for the rest.
        last_logits = torch.zeros(
            B, ne_logits.shape[1], device=device, dtype=ne_logits.dtype,
        )
        ne_idx = torch.tensor(non_empty_b, device=device, dtype=torch.long)
        last_logits[ne_idx] = ne_logits

        # Cleanup
        del prefix_K_layers, prefix_V_layers, dim_K_layers, dim_V_layers

        return self._finalise_setwise_scores(
            last_logits.float(), N, B, inv_perm, positive_idx,
        )

    def _finalise_setwise_scores(
        self, last_logits: torch.Tensor, N: int, B: int,
        inv_perm: list[int], positive_idx: int,
    ) -> dict:
        device = self.device
        letter_ids_t = torch.tensor(self._letter_ids[:N], device=last_logits.device)
        letter_logits = last_logits[:, letter_ids_t].float()    # (B, N) shuffled
        inv_perm_t = torch.tensor(inv_perm, device=letter_logits.device,
                                   dtype=torch.long)
        scores_orig = torch.empty_like(letter_logits)
        scores_orig[:, inv_perm_t] = letter_logits              # (B, N) original

        all_ranks, all_ndcgs, all_scores = [], [], []
        for b in range(B):
            row = scores_orig[b].cpu().tolist()
            sorted_indices = sorted(range(N), key=lambda i: -row[i])
            rank = sorted_indices.index(positive_idx) + 1
            ndcg = 1.0 / math.log2(rank + 1)
            all_ranks.append(rank)
            all_ndcgs.append(ndcg)
            all_scores.append(row)

        return {
            "ranks": torch.tensor(all_ranks, device=device, dtype=torch.long),
            "ndcg": torch.tensor(all_ndcgs, device=device, dtype=torch.float),
            "reward": torch.tensor(all_ndcgs, device=device, dtype=torch.float),
            "scores": torch.tensor(all_scores, device=device, dtype=torch.float),
        }

    # =================================================================
    # Trainable parameters
    # =================================================================
    def trainable_parameters(self):
        # Base LLM is frozen — only the policy module has trainable params.
        for param in self.policy.parameters():
            if param.requires_grad:
                yield param
