"""Chống rò rỉ giữa kho tham chiếu và tập đánh giá (design mục 2.4)."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def hash_overlap(gallery_hashes: Sequence[str], eval_hashes: Sequence[str]) -> List[tuple]:
    """Cặp (i_gallery, j_eval) có cùng hash nội dung."""
    pos = {}
    for i, h in enumerate(gallery_hashes):
        pos.setdefault(h, []).append(i)
    return [(i, j) for j, h in enumerate(eval_hashes) for i in pos.get(h, [])]


def near_duplicates(Xg: np.ndarray, Xe: np.ndarray, thr: float = 0.97) -> List[tuple]:
    """Cặp (i_gallery, j_eval, sim) có cos sim > thr (embedding đã L2-norm)."""
    if len(Xg) == 0 or len(Xe) == 0:
        return []
    S = Xg @ Xe.T
    ii, jj = np.nonzero(S > thr)
    return [(int(i), int(j), float(S[i, j])) for i, j in zip(ii, jj)]


def within_near_duplicates(X: np.ndarray, thr: float = 0.95) -> List[tuple]:
    """Cặp (i, j, sim), i < j, trong cùng một tập (E0: ảnh trùng gần trong kho)."""
    S = X @ X.T
    ii, jj = np.nonzero(np.triu(S > thr, k=1))
    return [(int(i), int(j), float(S[i, j])) for i, j in zip(ii, jj)]


def check_leakage(gallery_hashes, eval_hashes, Xg, Xe, thr: float = 0.97) -> dict:
    h = hash_overlap(gallery_hashes, eval_hashes)
    nd = near_duplicates(Xg, Xe, thr)
    return {"hash_dups": h, "near_dups": nd, "ok": not h and not nd}
