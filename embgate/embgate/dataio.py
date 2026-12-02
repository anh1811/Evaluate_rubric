"""Đọc/kiểm manifest, thư mục kết quả, metadata của lần chạy."""
from __future__ import annotations

import json
import platform
import subprocess
import time
import warnings
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from .config import Config, require

GALLERY_COLS = ["image_path", "subject_id", "source", "label_checked"]
EVAL_COLS = ["image_path", "target_subject_id", "prompt_id", "concept_group", "gen_model",
             "prompt_type", "human_mean", "split"]


def slugify(s: str) -> str:
    """'Áo Nhật Bình' -> 'ao_nhat_binh'; 'ao-dai nam' -> 'ao_dai_nam'. Dùng để khớp tên thư mục
    keyword với subject_id."""
    import re
    import unicodedata
    s = unicodedata.normalize("NFD", str(s)).replace("đ", "d").replace("Đ", "D")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _check_cols(df, cols, name):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{name} thiếu cột {miss}; có: {list(df.columns)}")


def _check_files(paths, name):
    miss = [p for p in paths if not Path(p).exists()]
    if miss:
        raise FileNotFoundError(
            f"{name}: {len(miss)} ảnh không tồn tại, ví dụ: {miss[:5]}. "
            "Sửa đường dẫn trong manifest (không tự thay ảnh khác).")


def load_gallery(cfg: Config) -> pd.DataFrame:
    p = require(cfg.path("gallery_manifest"), "manifest_gallery.csv")
    df = pd.read_csv(p)
    _check_cols(df, GALLERY_COLS, p.name)
    if "bbox" not in df.columns:
        df["bbox"] = None
    df["label_checked"] = df["label_checked"].astype(str).str.lower().isin(["true", "1", "yes"])
    _check_files(df.image_path, p.name)
    counts = df.subject_id.value_counts()
    low = counts[counts < cfg.min_per_class]
    if len(low):
        warnings.warn(f"{len(low)}/{len(counts)} lớp có < min_per_class={cfg.min_per_class} ảnh: "
                      + ", ".join(f"{k}={v}" for k, v in low.items()))
    return df.reset_index(drop=True)


def load_eval(cfg: Config) -> pd.DataFrame:
    p = require(cfg.path("eval_manifest"), "manifest_eval.csv (tạo bằng scripts/import_177.py)")
    df = pd.read_csv(p)
    _check_cols(df, EVAL_COLS, p.name)
    _check_files(df.image_path, p.name)
    return df.reset_index(drop=True)


def parse_list(s: str | None, default: List[str]) -> List[str]:
    return [t.strip() for t in s.split(",") if t.strip()] if s else list(default)


def parse_crop(s: str | None) -> List[bool]:
    vals = parse_list(s, ["off", "on"])
    bad = [v for v in vals if v not in ("on", "off")]
    if bad:
        raise ValueError(f"--crop chỉ nhận on/off, nhận {bad}")
    return [v == "on" for v in vals]


def run_dir(cfg: Config, run_id: str | None, prefix: str) -> Path:
    rid = run_id or f"{prefix}_{time.strftime('%Y%m%d-%H%M%S')}"
    d = cfg.path("results_dir") / rid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _version(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "?")
    except Exception:
        return None


def run_meta(cfg: Config, extra: dict | None = None) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cfg.root, capture_output=True,
                                text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "."], cwd=cfg.root,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:
        commit, dirty = None, None
    cdump = cfg.model_dump() if hasattr(cfg, "model_dump") else cfg.dict()
    return {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": commit, "git_dirty": dirty,
        "python": platform.python_version(),
        "libs": {m: _version(m) for m in ["numpy", "pandas", "sklearn", "scipy", "torch",
                                          "transformers", "umap", "ultralytics", "pydantic"]},
        "models": {"encoders": {e: cfg.encoder_ids.get(e) for e in cfg.encoders},
                   "detector": cfg.crop.detector,
                   "detector_id": cfg.crop.detector_ids.get(cfg.crop.detector)},
        "bootstrap_seed": cfg.bootstrap.seed,
        "config": cdump,
        **(extra or {}),
    }


def save_table(df: pd.DataFrame, path: Path) -> Path:
    """parquet nếu có pyarrow, không thì csv. Cột dict/list được JSON hoá."""
    df = df.copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (dict, list))).any():
            df[c] = df[c].map(lambda v: json.dumps(v, ensure_ascii=False))
    try:
        df.to_parquet(path.with_suffix(".parquet"), index=False)
        return path.with_suffix(".parquet")
    except Exception:
        df.to_csv(path.with_suffix(".csv"), index=False)
        return path.with_suffix(".csv")


def dump_json(obj, path: Path) -> None:
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        return str(o)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=conv), encoding="utf-8")


def fmt_ci(d: dict, pct: bool = True) -> str:
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.3f}")
    if d is None or d.get("value") is None or np.isnan(d["value"]):
        return "n/a"
    return f"{f(d['value'])} [{f(d['lo'])}, {f(d['hi'])}]"
