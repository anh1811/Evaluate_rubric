"""AUC, Pearson, pairwise accuracy, catch@false_reject — đều nhận chỉ số idx (có lặp)
để dùng trực tiếp trong bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def auc(pos_scores, neg_scores) -> float:
    """P(score_pos > score_neg) + 0,5·P(bằng). NaN nếu thiếu một phía."""
    p = np.asarray(pos_scores, float)
    n = np.asarray(neg_scores, float)
    p, n = p[~np.isnan(p)], n[~np.isnan(n)]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    r = rankdata(np.concatenate([p, n]))
    return float((r[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def auc_ok_vs_wrong(score, is_ok, is_wrong) -> float:
    """AUC phân biệt ok (điểm cao) với wrong (điểm thấp); ảnh vùng giữa đã bị loại qua mask."""
    s = np.asarray(score, float)
    return auc(s[np.asarray(is_ok, bool)], s[np.asarray(is_wrong, bool)])


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < 3 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def nanmean(x) -> float:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")


def threshold_at_false_reject(score_ok, max_fr: float) -> float:
    """Ngưỡng thr lớn nhất sao cho tỉ lệ ảnh ok có score < thr không vượt max_fr."""
    s = np.sort(np.asarray(score_ok, float)[~np.isnan(np.asarray(score_ok, float))])
    if len(s) == 0:
        return float("nan")
    k = int(np.floor(max_fr * len(s)))
    return float(s[k]) if k < len(s) else float("inf")


def catch_at_false_reject(score, is_ok, is_wrong, max_fr: float) -> dict:
    """Loại ảnh có score < thr; báo tỉ lệ bắt ảnh wrong và tỉ lệ báo nhầm thực tế trên ok."""
    s = np.asarray(score, float)
    ok, wr = np.asarray(is_ok, bool), np.asarray(is_wrong, bool)
    thr = threshold_at_false_reject(s[ok], max_fr)
    return {"thr": thr,
            "catch": float(np.mean(s[wr] < thr)) if wr.any() else float("nan"),
            "false_reject": float(np.mean(s[ok] < thr)) if ok.any() else float("nan"),
            "n_ok": int(ok.sum()), "n_wrong": int(wr.sum())}
