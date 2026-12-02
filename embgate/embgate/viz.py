"""UMAP theo nhóm dễ nhầm, histogram (E2), trang láng giềng (báo cáo)."""
from __future__ import annotations

import html
import os
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def embed_2d(X: np.ndarray, seed: int = 0):
    """UMAP (cosine) nếu cài umap-learn, không thì PCA — tên phương pháp trả kèm để ghi lên hình."""
    n = len(X)
    if n < 4:
        return None, None
    try:
        import umap
        nn = max(2, min(15, n - 1))
        return umap.UMAP(n_neighbors=nn, metric="cosine", random_state=seed).fit_transform(X), "UMAP"
    except ImportError:
        warnings.warn("chưa cài umap-learn -> dùng PCA cho hình 2D")
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(X), "PCA"


def scatter_group(X: np.ndarray, labels: Sequence[str], title: str, out: Path, seed: int = 0):
    Z, how = embed_2d(X, seed)
    if Z is None:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    labels = np.asarray(labels)
    for c in sorted(set(labels)):
        m = labels == c
        ax.scatter(Z[m, 0], Z[m, 1], s=28, label=f"{c} (n={m.sum()})", alpha=0.85)
    ax.set_title(f"{title} — {how}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def hist_compare(a, b, labels, title, out: Path, bins=30):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for v, l in zip([a, b], labels):
        ax.hist(np.asarray(v, float), bins=bins, alpha=0.55, label=l, density=True)
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def neighbors_html(rows: Sequence[dict], out: Path, title: str = "Láng giềng gần nhất"):
    """rows: {query, target, pred, correct, neighbors:[{path,label,sim}], note}.
    Ảnh nhúng bằng đường dẫn tương đối tới file html (mở trên máy có ảnh)."""
    base = out.parent

    def img(p):
        try:
            rel = os.path.relpath(p, base)
        except ValueError:
            rel = p
        return f'<img src="{html.escape(rel)}" loading="lazy">'

    parts = [f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>"
             "body{font:13px sans-serif;margin:16px}.r{display:flex;gap:8px;margin:10px 0;"
             "padding:8px;border-bottom:1px solid #ddd;flex-wrap:wrap}.c{width:150px}"
             ".c img{width:150px;height:150px;object-fit:contain;background:#eee}"
             ".bad{color:#b00;font-weight:bold}.ok{color:#070}</style>",
             f"<h2>{html.escape(title)}</h2>"]
    for r in rows:
        cls = "ok" if r.get("correct") else "bad"
        parts.append("<div class='r'><div class='c'>" + img(r["query"]) +
                     f"<div>đích: <b>{html.escape(str(r['target']))}</b></div>"
                     f"<div class='{cls}'>dự đoán: {html.escape(str(r['pred']))}</div>"
                     f"<div>{html.escape(str(r.get('note', '')))}</div></div>")
        for nb in r["neighbors"]:
            parts.append(f"<div class='c'>{img(nb['path'])}<div>{html.escape(nb['label'])}"
                         f" · {nb['sim']:.3f}</div></div>")
        parts.append("</div>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
