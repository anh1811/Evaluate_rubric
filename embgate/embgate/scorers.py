"""4 cách chấm trên kho tham chiếu (design mục 3.3).

Mỗi scorer trả về điểm thô s_c cho từng lớp ứng viên c; xác suất p_c = softmax(s_c / T) với
T = τ cho knn/topm/prototype, T = 1 cho linprobe (s_c đã là log-xác suất).

knn: s_c = τ·log( Σ_{láng giềng thuộc c trong top-k} exp(sim/τ) ), nên softmax(s/τ) đúng bằng
     phiếu bầu có trọng số đã chuẩn hoá; lớp không có láng giềng trong top-k nhận s_c = EMPTY.
     balance=True: top-k lấy riêng trong từng lớp và lấy trung bình (xem _knn).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

EMPTY = -2.0   # thấp hơn mọi cos sim


class Gallery:
    def __init__(self, X: np.ndarray, labels: Sequence[str], paths: Optional[Sequence[str]] = None):
        self.X = np.asarray(X, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=object)
        self.paths = np.asarray(paths if paths is not None else [""] * len(labels), dtype=object)
        if len(self.X) != len(self.labels):
            raise ValueError("số embedding và số nhãn kho không khớp")

    @property
    def classes(self) -> List[str]:
        return sorted(set(self.labels.tolist()))

    def counts(self) -> Dict[str, int]:
        u, c = np.unique(self.labels.astype(str), return_counts=True)
        return dict(zip(u.tolist(), c.tolist()))

    def subset(self, mask: np.ndarray) -> "Gallery":
        return Gallery(self.X[mask], self.labels[mask], self.paths[mask])


def _knn(sims, labels, cands, k, tau, balance):
    """balance=False: đúng nghĩa đen của spec — top-k chung, cộng exp(sim/τ) theo lớp.
    balance=True: top-min(k, n_c) RIÊNG trong từng lớp, lấy trung bình exp(sim/τ).
      (Chia tổng top-k chung cho n_c không đủ: lớp 50 ảnh chiếm hết top-k thì lớp 1 ảnh có
      0 phiếu, chia gì cũng vẫn 0 — xem test_scorers::test_balance_*.)"""
    ref = sims.max()                                   # trừ max để tránh tràn số
    s = {}
    if balance:
        for c in cands:
            v = np.sort(sims[labels == c])[::-1][:k]
            s[c] = float(ref + tau * np.log(np.exp((v - ref) / tau).mean()))
        return s
    order = np.argsort(-sims)[:k]
    for c in cands:
        nb = order[labels[order] == c]
        s[c] = (float(ref + tau * np.log(np.exp((sims[nb] - ref) / tau).sum()))
                if len(nb) else EMPTY)
    return s


def _topm(sims, labels, cands, m):
    s = {}
    for c in cands:
        v = np.sort(sims[labels == c])[::-1]
        s[c] = float(v[:min(m, len(v))].mean())
    return s


def _prototype(x, X, labels, cands):
    s = {}
    for c in cands:
        mu = X[labels == c].mean(0)
        s[c] = float(x @ (mu / max(np.linalg.norm(mu), 1e-12)))
    return s


def _linprobe(x, X, labels, cands, min_n):
    from sklearn.linear_model import LogisticRegression
    for c in cands:
        if (labels == c).sum() < min_n:
            return None
    if len(cands) < 2:
        return None
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0)
    clf.fit(X, labels.astype(str))
    lp = clf.predict_log_proba(x[None])[0]
    return {c: float(v) for c, v in zip(clf.classes_.tolist(), lp)}


def raw_scores(method: str, gal: Gallery, x: np.ndarray, cands: Sequence[str], *, k=5, m=3,
               tau=0.05, balance=True, min_per_class_probe=10,
               exclude: Optional[int] = None) -> Optional[Dict[str, float]]:
    """s_c cho các lớp trong cands có ít nhất 1 ảnh trong kho (sau khi bỏ `exclude`).
    Trả None nếu scorer không áp dụng được (linprobe thiếu ảnh)."""
    keep = np.isin(gal.labels, list(cands))
    if exclude is not None:
        keep[exclude] = False
    X, labels = gal.X[keep], gal.labels[keep]
    present = [c for c in cands if (labels == c).any()]
    if not present:
        return None
    sims = X @ x
    if method == "knn":
        return _knn(sims, labels, present, k, tau, balance)
    if method == "topm":
        return _topm(sims, labels, present, m)
    if method == "prototype":
        return _prototype(x, X, labels, present)
    if method == "linprobe":
        return _linprobe(x, X, labels, present, min_per_class_probe)
    raise ValueError(method)


def softmax_scores(s: Dict[str, float], T: float) -> Dict[str, float]:
    keys = list(s)
    v = np.array([s[c] for c in keys]) / T
    v = np.exp(v - v.max())
    v = v / v.sum()
    return dict(zip(keys, v.tolist()))


def temperature(method: str, tau: float) -> float:
    return 1.0 if method == "linprobe" else tau
