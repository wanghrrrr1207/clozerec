"""
Data loading for GRPO ranking task (listwise NDCG version).

Each sample = 1 positive item + (N-1) negatives.
Negatives are sampled from other users' target items with text-deduplication
to avoid identical genre strings breaking the ranking signal.
"""
import json
import os
import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset


DOMAIN_CONFIGS = {
    "movielens": {
        "item_noun": "movie",
        "item_plural": "Movies",
        "history_count": "Movies watched",
        "category_label": "Genres",
        "category_field": "genres",
        "category_sep": "|",
        "tag_field": "tags",
    },
    "amazon_books": {
        "item_noun": "book",
        "item_plural": "Books",
        "history_count": "Books read",
        "category_label": "Categories",
        "category_field": "categories",
        "category_sep": ">",
        "tag_field": None,
    },
}


def _infer_domain(*paths: str | None) -> str:
    joined = " ".join(p or "" for p in paths).lower()
    if "amazon_books" in joined or "books" in joined:
        return "amazon_books"
    return "movielens"


def _domain_config(domain: str) -> dict:
    if domain == "auto":
        domain = "movielens"
    if domain not in DOMAIN_CONFIGS:
        raise ValueError(
            f"Unknown domain={domain!r}. Expected one of {sorted(DOMAIN_CONFIGS)}."
        )
    return DOMAIN_CONFIGS[domain]


@dataclass
class GRPOSample:
    user_id: str
    dim_texts: list[str]           # N_dim filled_text strings (used by evaluator)
    dim_values: list[str]          # N_dim filled_value strings
    dim_valid: list[bool]          # N_dim bool: True if filled_value is informative
    # Ranking candidates — LIST OF GROUPS for variance reduction.
    # Each group is (candidate_items, positive_idx) with the same positive item
    # but different negatives. The evaluator averages NDCG across groups.
    candidate_groups: list[tuple[list[str], int]]   # [(items, positive_idx), ...]

    # ===== Policy input — split into user/dim parts for transformer =====
    # user_only_text: stats + history, NO dim filled values
    # dim_text_list: 15 strings, each "[dim_name]: filled_text"
    user_only_text: str = ""
    dim_text_list: list[str] = None  # type: ignore

    # ===== Optional precomputed embeddings (filled in by GRPODataset
    # if a cache_dir is provided). Saves a Qwen forward at training time. =====
    user_emb_raw: torch.Tensor | None = None   # (qwen_hidden,) bf16
    dim_emb_raw: torch.Tensor | None = None    # (n_dims, qwen_hidden) bf16

    # Backward-compat: first group items/pos_idx, used by diagnose/validate scripts
    candidate_items: list[str] = None          # type: ignore
    positive_idx: int = 0


# ---- Tag filtering: remove evaluative/leakage-prone tags ----
# These tags reveal a user's opinion about the movie, which would
# leak labels into the evaluator. Descriptive tags (genre-like,
# actor names, themes) are safe.
EVALUATIVE_TAG_KEYWORDS = {
    # direct positive/negative opinions
    "favorite", "favourites", "favorites", "love", "loved", "hate", "hated",
    "best", "worst", "awesome", "amazing", "terrible", "awful",
    "masterpiece", "brilliant", "perfect", "great movie",
    "bad movie", "boring", "overrated", "underrated",
    # personal reactions
    "skipped", "didn't get", "didn't like", "not for me",
    "book was better", "would watch again", "to see", "to watch",
    "in queue", "in netflix queue", "wishlist", "on disc",
    "almost favorite", "recommended", "must see", "must watch",
    "disappointing", "surprised", "unexpected",
    # rating-like
    "cheers", "jeers",
}


def _is_evaluative_tag(tag: str) -> bool:
    t = tag.strip().lower()
    if not t:
        return True
    # pure numeric / rating tokens: "3.5", "4", "5/5", "70mm" (ok), "afi #75"
    # Numbers alone → treat as rating (leak)
    bare = t.replace(".", "").replace("/", "").replace("-", "")
    if bare.isdigit():
        return True
    # Starts with rating patterns like "1/5", "4/5"
    if len(t) >= 3 and t[0].isdigit() and t[1] == "/" and t[2].isdigit():
        return True
    # Keyword match (substring)
    for kw in EVALUATIVE_TAG_KEYWORDS:
        if kw in t:
            return True
    return False


def _filter_safe_tags(tags_str: str, max_tags: int = 5) -> str:
    if not tags_str:
        return ""
    tags = [t.strip() for t in tags_str.split(",")]
    safe = [t for t in tags if t and not _is_evaluative_tag(t)]
    return ", ".join(safe[:max_tags])


def _item_category_set(item: dict, domain: str = "movielens") -> set[str]:
    cfg = _domain_config(domain)
    raw = item.get(cfg["category_field"], "") or item.get("genres", "") or item.get("category", "")
    sep = cfg["category_sep"]
    return {x.strip() for x in str(raw).split(sep) if x.strip()}


def _build_item_text(
    item: dict,
    use_title: bool = True,
    use_tags: bool = True,
    domain: str = "movielens",
) -> str:
    parts = []
    if use_title:
        title = item.get("title", "").strip()
        if title:
            parts.append(f"Title: {title}")
    cfg = _domain_config(domain)
    category = str(
        item.get(cfg["category_field"], "") or item.get("genres", "") or item.get("category", "")
    ).strip()
    if category:
        parts.append(f"{cfg['category_label']}: {category}")
    tag_field = cfg.get("tag_field")
    if use_tags and tag_field:
        safe_tags = _filter_safe_tags(item.get(tag_field, ""))
        if safe_tags:
            parts.append(f"Tags: {safe_tags}")
    return ", ".join(parts)


def _compute_user_stats(user_data: dict, domain: str = "movielens") -> str:
    all_history = (user_data.get("profile_history") or []) + \
                  (user_data.get("recent_history") or [])
    if not all_history:
        return "No history available."

    cfg = _domain_config(domain)
    # Genre/category distribution
    category_count: dict[str, int] = {}
    ratings = []
    sentiments = {"like": 0, "neutral": 0, "dislike": 0}

    for item in all_history:
        for c in _item_category_set(item, domain):
            category_count[c] = category_count.get(c, 0) + 1
        if item.get("rating") is not None:
            ratings.append(float(item["rating"]))
        sent = item.get("sentiment", "")
        if sent in sentiments:
            sentiments[sent] += 1

    total_categories = sum(category_count.values()) or 1
    top_categories = sorted(category_count.items(), key=lambda x: -x[1])[:4]
    category_str = ", ".join(
        f"{c}({100*n//total_categories}%)" for c, n in top_categories
    )

    avg_rating = sum(ratings) / len(ratings) if ratings else 0
    rating_std = (sum((r - avg_rating)**2 for r in ratings) / len(ratings))**0.5 if len(ratings) > 1 else 0

    total_sent = sum(sentiments.values()) or 1
    like_ratio = sentiments["like"] / total_sent

    n_items = len(all_history)

    lines = [
        f"- {cfg['history_count']}: {n_items}",
        f"- Top {cfg['category_label'].lower()}: {category_str}",
        f"- Avg rating: {avg_rating:.1f}, Std: {rating_std:.1f}",
        f"- Like ratio: {100*like_ratio:.0f}%",
    ]
    return "\n".join(lines)


def _build_user_only_text(
    user_data: dict, max_history: int = 20, domain: str = "movielens",
) -> str:
    all_history = (user_data.get("profile_history") or []) + \
                  (user_data.get("recent_history") or [])
    selected = all_history[-max_history:]
    lines = []
    cfg = _domain_config(domain)
    for item in selected:
        parts = [f"Title: {item.get('title', 'Unknown')}"]
        category = item.get(cfg["category_field"]) or item.get("genres") or item.get("category")
        if category:
            parts.append(f"{cfg['category_label']}: {category}")
        if item.get("sentiment"):
            parts.append(f"Sentiment: {item['sentiment']}")
        if item.get("rating") is not None:
            parts.append(f"Rating: {item['rating']}")
        lines.append(", ".join(parts))
    history_text = "\n".join(lines)
    stats_text = _compute_user_stats(user_data, domain=domain)

    return (
        f"## User Statistics:\n{stats_text}\n\n"
        f"## User History:\n{history_text}\n\n"
        f"Encode this user's profile."
    )


def _build_dim_text_list(
    dim_texts: list[str], templates: list[dict],
) -> list[str]:
    out = []
    for i, t in enumerate(templates):
        dim_name = t.get("dimension", f"dim_{i}")
        filled = dim_texts[i] if i < len(dim_texts) else ""
        out.append(f"[{dim_name}]: {filled}")
    return out


class GRPODataset(Dataset):

    def __init__(
        self,
        filled_path: str,
        data_path: str,
        template_path: str,
        n_candidates: int = 10,
        max_history: int = 20,
        seed: int = 42,
        n_candidate_groups: int = 3,   # reward is averaged across this many groups
        cache_dir: str | None = None,  # NEW: directory with precomputed user/dim embeddings
        domain: str = "auto",
    ):
        if domain == "auto":
            domain = _infer_domain(filled_path, data_path, template_path, cache_dir)
        self.domain = domain
        self.n_candidate_groups = n_candidate_groups
        self.rng = random.Random(seed)

        # ---------- Optionally load precomputed embeddings ----------
        # If cache_dir is provided, we expect:
        #   {cache_dir}/user_emb_raw.pt   dict[user_id -> tensor(qwen_hidden,)]
        #   {cache_dir}/dim_emb_raw.pt    dict[user_id -> tensor(n_dims, qwen_hidden)]
        #   {cache_dir}/meta.json         {model_name, hidden_size, n_dims, dtype, ...}
        # On a cache miss for a given user_id at __getitem__ time we leave
        # the embedding fields as None — the trainer will fall back to
        # on-the-fly encoding (slow path, mostly for debugging).
        self._user_emb_cache: dict | None = None
        self._dim_emb_cache: dict | None = None
        self._cache_meta: dict | None = None
        if cache_dir is not None:
            import os
            user_pt = os.path.join(cache_dir, "user_emb_raw.pt")
            dim_pt = os.path.join(cache_dir, "dim_emb_raw.pt")
            meta_json = os.path.join(cache_dir, "meta.json")
            if not (os.path.exists(user_pt) and os.path.exists(dim_pt)):
                raise FileNotFoundError(
                    f"cache_dir={cache_dir} missing user_emb_raw.pt or "
                    f"dim_emb_raw.pt — run precompute_embeddings.py first."
                )
            print(f"[GRPODataset] loading precomputed embeddings from {cache_dir}")
            self._user_emb_cache = torch.load(user_pt, map_location="cpu", weights_only=True)
            self._dim_emb_cache = torch.load(dim_pt, map_location="cpu", weights_only=True)
            if os.path.exists(meta_json):
                with open(meta_json) as f:
                    self._cache_meta = json.load(f)
            print(f"[GRPODataset] cached: {len(self._user_emb_cache)} users, "
                  f"meta={self._cache_meta}")

        # Load templates
        with open(template_path) as f:
            tpl_data = json.load(f)
        self.templates = tpl_data["templates"] if isinstance(tpl_data, dict) else tpl_data
        self.n_dims = len(self.templates)

        # Load all user data
        all_records = []
        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                all_records.append(json.loads(line))

        # Relabel: rating >= 4 → like(positive), rating <= 3 → dislike (includes neutral).
        # This gives roughly 50/50 split and a cleaner binary signal.
        def _get_label(rec: dict) -> int:
            target = rec.get("target", {})
            rating = target.get("rating")
            if rating is not None:
                return 1 if rating >= 4.0 else 0
            # Fallback to string label if rating missing
            label_str = rec.get("label", "")
            return 1 if label_str == "like" else 0

        # Index by user_id
        user_data = {}
        for rec in all_records:
            uid = rec.get("user_id")
            user_data[uid] = {"data": rec, "label": _get_label(rec)}

        n_like = sum(1 for v in user_data.values() if v["label"] == 1)
        n_dislike = len(user_data) - n_like
        print(f"[GRPODataset] user labels — like: {n_like}, dislike: {n_dislike}")

        # Build global negative pool from ALL users' targets.
        # We store (item_text, title) pairs so the per-user sampling later
        # can filter out items the user has already seen (by title).
        seen_texts = set()
        # self.neg_pool: list[tuple[str, str]] = []  # (item_text, title)
        self.neg_pool: list[tuple[str, str, set]] = []
        self._neg_category_to_indices: dict[str, list[int]] = {}
        

        for rec in all_records:
            target = rec.get("target", {})
            item_text = _build_item_text(target, domain=self.domain)
            title = target.get("title", "").strip()
            categories = _item_category_set(target, domain=self.domain)
            if item_text and item_text not in seen_texts:
                seen_texts.add(item_text)
               
                
                idx = len(self.neg_pool)
                self.neg_pool.append((item_text, title, categories))
                for category in categories:
                    self._neg_category_to_indices.setdefault(category, []).append(idx)
                # self.neg_pool.append((item_text, title))
        print(f"[GRPODataset] negative pool (dedup): {len(self.neg_pool)} unique items")
        all_neg_indices = list(range(len(self.neg_pool)))

        def _sample_negatives_from_indices(
            indices: list[int],
            count: int,
            seen_titles: set[str],
            pos_text: str,
            excluded_indices: set[int] | None = None,
            used_texts: set[str] | None = None,
        ) -> list[str]:
            if count <= 0 or not indices:
                return []
            excluded_indices = excluded_indices or set()
            used_texts = used_texts or set()
            chosen: list[str] = []
            tried: set[int] = set()
            # Random probing keeps easy-negative sampling cheap when the pool is large.
            max_attempts = max(count * 40, min(len(indices) * 2, 2000))
            attempts = 0
            while len(chosen) < count and attempts < max_attempts and len(tried) < len(indices):
                attempts += 1
                idx = self.rng.choice(indices)
                if idx in tried:
                    continue
                tried.add(idx)
                if idx in excluded_indices:
                    continue
                text, title, _ = self.neg_pool[idx]
                if text == pos_text or title in seen_titles or text in used_texts:
                    continue
                chosen.append(text)
                used_texts.add(text)

            # Deterministic fallback for rare cases where random probing misses.
            if len(chosen) < count:
                for idx in indices:
                    if idx in tried or idx in excluded_indices:
                        continue
                    text, title, _ = self.neg_pool[idx]
                    if text == pos_text or title in seen_titles or text in used_texts:
                        continue
                    chosen.append(text)
                    used_texts.add(text)
                    if len(chosen) >= count:
                        break
            return chosen

        # Load fillings (best candidate per user by num_filled)
        fillings = {}
        with open(filled_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                uid = rec.get("user_id")
                if uid not in fillings or rec.get("num_filled", 0) > fillings[uid].get("num_filled", 0):
                    fillings[uid] = rec

        # Build samples — only "like" users (need a real positive target for ranking)
        self.samples: list[GRPOSample] = []
        skipped_neg = 0
        skipped_nopos = 0
        for uid in user_data:
            if uid not in fillings:
                continue
            ud = user_data[uid]
            if ud["label"] != 1:
                continue

            fill = fillings[uid]
            fts = fill.get("filled_templates", [])
            if len(fts) != self.n_dims:
                continue

            dim_texts, dim_values, dim_valid = [], [], []
            for ft in fts:
                val = ft.get("filled_value", "[MISSING]")
                txt = ft.get("filled_text", "")
                dim_texts.append(txt)
                dim_values.append(val)
                dim_valid.append(
                    val != "[MISSING]" and not val.lower().startswith("insufficient")
                )

            # If nothing is valid, skip (policy has nothing to select from)
            if not any(dim_valid):
                skipped_nopos += 1
                continue

            # Build candidate set: 1 positive + (N-1) negatives.
            target = ud["data"].get("target", {})
            pos_text = _build_item_text(target, domain=self.domain)
            pos_title = target.get("title", "").strip()
            if not pos_text:
                skipped_nopos += 1
                continue

            # Collect all titles the user has already seen (history + target)
            # to filter out FALSE NEGATIVES — items in the negative pool that
            # the user has actually interacted with.
            seen_titles = set()
            for hist_item in (ud["data"].get("profile_history") or []):
                t = hist_item.get("title", "").strip()
                if t:
                    seen_titles.add(t)
            for hist_item in (ud["data"].get("recent_history") or []):
                t = hist_item.get("title", "").strip()
                if t:
                    seen_titles.add(t)
            seen_titles.add(pos_title)

            # Sample negatives: different text from positive AND title not in
            # user's seen set.

            # pool = [
            #     text for (text, title) in self.neg_pool
            #     if text != pos_text and title not in seen_titles
            # ]
            # We need enough negatives to build `n_candidate_groups` *disjoint-ish*
            # groups — we sample independently per group, so pool just needs to be
            # >= n_candidates - 1 and big enough that repeated sampling isn't
            # mostly duplicates.
            # if len(pool) < n_candidates - 1:
            #     skipped_neg += 1
            #     continue
            # Sample negatives with HARD NEGATIVE strategy:
            # Hard negatives share at least one genre/category with the positive item.
            # These force the evaluator to rely on profile information to
            # distinguish positive from negatives — random negatives are too
            # easy (different genre → Qwen can rank without looking at profile).
            #
            # Strategy: ~half hard (genre overlap) + ~half easy (no overlap)
            # to keep ranking task informative but not impossibly hard.
            pos_categories = _item_category_set(target, domain=self.domain)

            # Determine hard/easy split: aim for ~half hard, fill rest with easy
            n_neg = n_candidates - 1
            hard_indices: set[int] = set()
            for category in pos_categories:
                hard_indices.update(self._neg_category_to_indices.get(category, []))
            hard_indices_list = list(hard_indices)
            # Build `n_candidate_groups` independent candidate sets.
            # Each group: same positive item but freshly-sampled negatives.
            # Positive_idx is also re-randomized per group for anti-position-bias.
            candidate_groups: list[tuple[list[str], int]] = []
            for _ in range(self.n_candidate_groups):
                used_texts: set[str] = set()
                hard_neg = _sample_negatives_from_indices(
                    hard_indices_list, n_neg // 2 + 1, seen_titles, pos_text,
                    used_texts=used_texts,
                )
                easy_neg = _sample_negatives_from_indices(
                    all_neg_indices, n_neg - len(hard_neg), seen_titles, pos_text,
                    excluded_indices=hard_indices, used_texts=used_texts,
                )
                if len(hard_neg) + len(easy_neg) < n_neg:
                    hard_neg.extend(_sample_negatives_from_indices(
                        hard_indices_list, n_neg - len(hard_neg) - len(easy_neg),
                        seen_titles, pos_text, used_texts=used_texts,
                    ))
                if len(hard_neg) + len(easy_neg) < n_neg:
                    skipped_neg += 1
                    continue
                negatives = hard_neg + easy_neg
                self.rng.shuffle(negatives)  # 打乱hard/easy顺序防position bias
                # negatives = self.rng.sample(pool, n_candidates - 1)
                positive_idx = self.rng.randint(0, n_candidates - 1)
                candidates = list(negatives)
                candidates.insert(positive_idx, pos_text)
                candidate_groups.append((candidates, positive_idx))

            user_only_text = _build_user_only_text(
                ud["data"], max_history=max_history, domain=self.domain,
            )
            self.samples.append(GRPOSample(
                user_id=uid,
                dim_texts=dim_texts,
                dim_values=dim_values,
                dim_valid=dim_valid,
                candidate_groups=candidate_groups,
                candidate_items=candidate_groups[0][0],       # backward-compat
                positive_idx=candidate_groups[0][1],          # backward-compat
                # NEW: split user/dim texts for the transformer policy
                user_only_text=user_only_text,
                dim_text_list=_build_dim_text_list(
                    dim_texts, self.templates,
                ),
            ))

        print(f"[GRPODataset] {len(self.samples)} ranking samples "
              f"(like users, {n_candidates} candidates each). "
              f"skipped: no_positive={skipped_nopos}, insufficient_neg_pool={skipped_neg}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # Lazy-attach cached embeddings if available. This lets the trainer
        # skip Qwen forward at training time. We do this in __getitem__
        # rather than at construction so that the cache load doesn't
        # multiply memory if someone clones samples.
        if (self._user_emb_cache is not None
                and sample.user_emb_raw is None
                and sample.user_id in self._user_emb_cache):
            sample.user_emb_raw = self._user_emb_cache[sample.user_id]
            sample.dim_emb_raw = self._dim_emb_cache[sample.user_id]
        return sample
