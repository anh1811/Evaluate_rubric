"""Cache embedding theo khoá sha1(nội dung ảnh) + encoder + crop_config (+ truy vấn crop).

Bố cục: <cache_dir>/emb/<encoder>/<crop_key>/<image_key>.npy
Chạy lại không encode lại ảnh đã có.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


@lru_cache(maxsize=None)
def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def query_hash(queries: Optional[List[str]]) -> str:
    if not queries:
        return ""
    return hashlib.sha1("|".join(queries).encode()).hexdigest()[:8]


def image_key(path: str, queries: Optional[List[str]] = None) -> str:
    """sha1 ảnh, kèm hash truy vấn crop khi crop bật (cùng ảnh, truy vấn khác -> crop khác)."""
    q = query_hash(queries)
    return file_sha1(str(path)) + (f"_{q}" if q else "")


class EmbCache:
    def __init__(self, cache_dir: str | Path, encoder: str, crop_key: str):
        self.dir = Path(cache_dir) / "emb" / encoder / crop_key
        self.dir.mkdir(parents=True, exist_ok=True)

    def _p(self, key: str) -> Path:
        return self.dir / f"{key}.npy"

    def get(self, key: str) -> Optional[np.ndarray]:
        p = self._p(key)
        return np.load(p) if p.exists() else None

    def put(self, key: str, vec: np.ndarray) -> None:
        tmp = self._p(key).with_suffix(".tmp.npy")
        np.save(tmp, np.asarray(vec, dtype=np.float32))
        tmp.replace(self._p(key))

    def get_many(self, keys: List[str]) -> Dict[str, np.ndarray]:
        return {k: v for k in keys if (v := self.get(k)) is not None}
