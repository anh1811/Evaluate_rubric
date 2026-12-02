"""Ghép cặp MỘT LẦN trên dữ liệu gốc (design mục 5.2).

Bootstrap về sau chỉ bốc khối chủ thể rồi lấy lại các cặp đã ghép sẵn của khối đó
(xem bootstrap.py). Không bao giờ bốc ảnh rồi mới ghép cặp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_pairs(df: pd.DataFrame, prompt_col: str = "prompt_id", human_col: str = "human_mean",
                group_col: str = "concept_group") -> pd.DataFrame:
    """Mọi cặp (i, j) cùng prompt_id có điểm người khác nhau.

    Trả về DataFrame cột: i, j (vị trí hàng trong df), sign (= sign(h_i - h_j)), group.
    group = concept_group của prompt (phải duy nhất trong một prompt).
    """
    df = df.reset_index(drop=True)
    rows = []
    for pid, sub in df.groupby(prompt_col, sort=True):
        groups = sub[group_col].unique()
        if len(groups) != 1:
            raise ValueError(f"prompt {pid!r} thuộc nhiều concept_group: {list(groups)}")
        idx = sub.index.to_numpy()
        h = sub[human_col].to_numpy(dtype=float)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if h[a] == h[b] or np.isnan(h[a]) or np.isnan(h[b]):
                    continue
                rows.append((int(idx[a]), int(idx[b]), int(np.sign(h[a] - h[b])), groups[0], pid))
    return pd.DataFrame(rows, columns=["i", "j", "sign", "group", "prompt_id"])


def pair_outcomes(pairs: pd.DataFrame, scores) -> np.ndarray:
    """1 nếu phương pháp xếp cùng chiều người, 0 nếu ngược, 0,5 nếu điểm bằng nhau.
    Cặp có điểm NaN ở một trong hai ảnh -> NaN (bỏ qua khi lấy trung bình)."""
    s = np.asarray(scores, dtype=float)
    d = s[pairs["i"].to_numpy()] - s[pairs["j"].to_numpy()]
    out = np.where(d == 0, 0.5, (np.sign(d) == pairs["sign"].to_numpy()).astype(float))
    out[np.isnan(d)] = np.nan
    return out
