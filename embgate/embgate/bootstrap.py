"""Bootstrap theo khối chủ thể + bootstrap ghép cặp (design mục 5.1, 5.3).

Mỗi lần lặp: bốc có hoàn lại G khối (G = số khối), lấy TOÀN BỘ quan sát của khối được bốc;
khối bị bốc 2 lần thì quan sát được tính 2 lần. "Quan sát" có thể là ảnh hoặc cặp đã ghép
sẵn (pairs.build_pairs) — với cặp, chỉ cần truyền nhãn khối của từng cặp.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

import numpy as np


def block_index(labels: Sequence) -> Dict[object, np.ndarray]:
    labels = np.asarray(labels, dtype=object)
    return {b: np.flatnonzero(labels == b) for b in sorted(set(labels.tolist()), key=str)}


def sample_blocks(rng: np.random.Generator, blocks: Sequence) -> list:
    blocks = list(blocks)
    return [blocks[i] for i in rng.integers(0, len(blocks), size=len(blocks))]


def indices_for(chosen: Sequence, bidx: Dict[object, np.ndarray]) -> np.ndarray:
    """Ghép chỉ số quan sát của các khối đã bốc (khối trùng -> chỉ số lặp lại)."""
    if not chosen:
        return np.array([], dtype=int)
    return np.concatenate([bidx[b] for b in chosen])


def _ci(point: float, samples: np.ndarray, reps: int, seed: int) -> dict:
    ok = samples[~np.isnan(samples)]
    lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
    return {"value": float(point), "lo": float(lo), "hi": float(hi),
            "reps": reps, "valid_reps": int(len(ok)), "seed": seed}


def cluster_bootstrap(labels: Sequence, stat: Callable[[np.ndarray], float],
                      reps: int = 5000, seed: int = 0) -> dict:
    """CI 95% cho stat(idx) — idx là chỉ số quan sát (có lặp) của một mẫu bootstrap.
    stat nên trả NaN khi mẫu không tính được (ví dụ AUC thiếu một lớp)."""
    bidx = block_index(labels)
    blocks = list(bidx)
    rng = np.random.default_rng(seed)
    full = np.arange(len(labels))
    samples = np.empty(reps)
    for r in range(reps):
        samples[r] = stat(indices_for(sample_blocks(rng, blocks), bidx))
    out = _ci(stat(full), samples, reps, seed)
    out["n_obs"], out["n_blocks"] = int(len(labels)), len(blocks)
    return out


def paired_bootstrap_diff(labels: Sequence, stat_a: Callable[[np.ndarray], float],
                          stat_b: Callable[[np.ndarray], float],
                          reps: int = 5000, seed: int = 0) -> dict:
    """CI cho hiệu stat_a - stat_b, cùng một mẫu bốc cho cả hai phương pháp."""
    bidx = block_index(labels)
    blocks = list(bidx)
    rng = np.random.default_rng(seed)
    full = np.arange(len(labels))
    samples = np.empty(reps)
    for r in range(reps):
        idx = indices_for(sample_blocks(rng, blocks), bidx)
        samples[r] = stat_a(idx) - stat_b(idx)
    out = _ci(stat_a(full) - stat_b(full), samples, reps, seed)
    out["n_obs"], out["n_blocks"] = int(len(labels)), len(blocks)
    out["significant"] = bool(not (out["lo"] <= 0 <= out["hi"]))
    out["note"] = ("khác biệt có ý nghĩa" if out["significant"]
                   else "không khác biệt có ý nghĩa")
    return out
