import re
import numpy as np
from functools import wraps, lru_cache

# ---------- helpers ----------
def _safe_int_year(y):
    try:
        return int(str(y))
    except Exception:
        return None

def _default_title_normalizer(s: str) -> str:
    # Lightweight canonicalizer for hash-map keys: trim, collapse spaces, casefold
    s = re.sub(r"\s+", " ", str(s).strip())
    return s.casefold()

@lru_cache(maxsize=32)
def _discounts(rec_num: int) -> np.ndarray:
    """
    Precompute DCG discounts for positions 0..rec_num-1:
      discount[0] = 1.0
      discount[i] = 1/log2(i+2) for i>=1
    Cached to avoid recomputation across batches.
    """
    rec_num = int(rec_num)
    d = np.ones(rec_num, dtype=np.float64)
    if rec_num > 1:
        idx = np.arange(1, rec_num, dtype=np.float64)
        d[1:] = 1.0 / np.log2(idx + 2.0)
    return d


# ---------- fast, position-aligned matching ----------
def evaluate_direct_match_aligned(
    item,
    rec_num: int,
    seen_field: str,
    rec_field: str,
    gt_field: str,
    gt_catalog,
    *,
    title_normalizer=None,
    year_tolerance: int = 2,
):
    """
    Fast, position-aligned matching using hash maps.

    Returns
    -------
    hits : np.ndarray of shape (rec_num,), dtype=int
        hits[pos] = 1 if the recommendation at `pos` matches some unused GT within ±year_tolerance
        AND is not seen, AND is in the provided catalog; otherwise 0.
        hits is aligned to the *original* positions; no filtering is done.

    Notes
    -----
    - Each GT (title,year) can be matched at most once. Among multiple predicted occurrences,
      only the first matching position gets credit.
    - OOC and seen recommendations get no credit but still occupy their position.
    - Catalog gating is exact on (title, year) pairs.
    """
    recs = item[rec_field]                                 # [(title, year), ...] as parsed by process_rec_raw
    seen_titles = set(item[seen_field])                    # set of titles to exclude
    groundtruths = item[gt_field]                          # [(title, year), ...]

    norm = title_normalizer or _default_title_normalizer
    rec_num = int(rec_num)
    L = min(len(recs), rec_num)
    hits = np.zeros(rec_num, dtype=np.int32)               # pad to rec_num with zeros

    # Build GT map: title_key -> {year: remaining_count}
    # (Counter semantics on years; usually counts are 1, but this is robust.)
    gt_years_by_title = {}
    for gt_title, gt_year in groundtruths:
        key = norm(gt_title)
        y = _safe_int_year(gt_year)
        if y is None:
            continue
        bucket = gt_years_by_title.setdefault(key, {})
        bucket[y] = bucket.get(y, 0) + 1

    # Greedy single pass over recs to respect earliest-position credit
    for pos in range(L):
        rec_title, rec_year = recs[pos]

        # seen gating
        if rec_title in seen_titles:
            continue

        # catalog gating (exact on (title, year))
        if (rec_title, rec_year) not in gt_catalog:
            continue

        y = _safe_int_year(rec_year)
        if y is None:
            continue

        key = norm(rec_title)
        bucket = gt_years_by_title.get(key)
        if not bucket:
            continue

        # Find a GT year within ±year_tolerance. Prefer closest (0, +1, -1, +2, -2, ...)
        matched_year = None
        if year_tolerance <= 0:
            if bucket.get(y, 0) > 0:
                matched_year = y
        else:
            # check 0 first, then +/-1, +/-2, ..., up to tolerance
            if bucket.get(y, 0) > 0:
                matched_year = y
            else:
                for d in range(1, year_tolerance + 1):
                    yp, ym = y + d, y - d
                    if bucket.get(yp, 0) > 0:
                        matched_year = yp
                        break
                    if bucket.get(ym, 0) > 0:
                        matched_year = ym
                        break

        if matched_year is None:
            continue

        # Mark this GT instance as used and credit this position
        hits[pos] = 1
        cnt = bucket[matched_year] - 1
        if cnt <= 0:
            del bucket[matched_year]
            if not bucket:
                del gt_years_by_title[key]
        else:
            bucket[matched_year] = cnt
    return hits