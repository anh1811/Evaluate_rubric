"""crop -> encoder -> vector L2-norm, có cache cả crop lẫn embedding.

Encoder và detector chỉ được nạp khi có ảnh chưa nằm trong cache.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .cache import EmbCache, image_key
from .crop import CropStore, build_detector, crop_subject, expand_box, parse_bbox
from .encoders import build_encoder


class Models:
    """Nạp lười encoder/detector, dùng chung giữa các lần gọi trong một script."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._enc: Dict[str, object] = {}
        self._det = None
        self._det_loaded = False

    def encoder(self, name):
        if name not in self._enc:
            print(f"[embgate] nạp encoder {name}", flush=True)
            self._enc[name] = build_encoder(name, self.cfg)
        return self._enc[name]

    def detector(self):
        if not self._det_loaded:
            print(f"[embgate] nạp detector {self.cfg.crop.detector}", flush=True)
            self._det = build_detector(self.cfg)
            self._det_loaded = True
        return self._det


def _key(path: str, subject: str, cfg, crop_on: bool, bbox) -> Tuple[str, Optional[List[str]]]:
    if not crop_on or cfg.crop.detector == "none":
        return image_key(path), None
    if bbox is not None:   # khung có sẵn trong manifest -> không cần detector
        tag = "bbox:" + ",".join(f"{v:.1f}" for v in bbox)
        return image_key(path, [tag]), None
    q = cfg.crop.queries(subject)
    return image_key(path, q), q


def get_crop(path: str, subject: str, cfg, crop_on: bool, models: Models, bbox=None):
    """-> (ảnh đã crop, info). Ảnh crop được cache ở cache/crops/<crop_key>/."""
    if not crop_on or cfg.crop.detector == "none":
        img = Image.open(path).convert("RGB")
        return img, {"crop_status": "off", "box": [0, 0, *img.size]}
    key, q = _key(path, subject, cfg, crop_on, bbox)
    store = CropStore(cfg.path("cache_dir"), cfg.crop.key(True))
    hit = store.load(key)
    if hit is not None:
        return hit
    img = Image.open(path).convert("RGB")
    if bbox is not None:
        b = expand_box(bbox, *img.size, cfg.crop.expand)
        out, info = img.crop(b), {"crop_status": "manifest_bbox", "box": list(b)}
    else:
        out, info = crop_subject(img, models.detector(), q, cfg.crop.expand)
    info.update({"src": str(path), "subject": subject, "queries": q})
    store.save(key, out, info)
    return out, info


def embed_rows(paths: Sequence[str], subjects: Sequence[str], cfg, encoder: str, crop_on: bool,
               models: Models, bboxes: Optional[Sequence] = None) -> Tuple[np.ndarray, List[dict]]:
    """Embedding cho từng (ảnh, chủ thể). Trả (X[n, d], crop_infos)."""
    n = len(paths)
    bboxes = [parse_bbox(b) for b in bboxes] if bboxes is not None else [None] * n
    cache = EmbCache(cfg.path("cache_dir"), encoder, cfg.crop.key(crop_on))
    keys = [_key(str(p), s, cfg, crop_on, b)[0] for p, s, b in zip(paths, subjects, bboxes)]
    vecs: List[Optional[np.ndarray]] = [cache.get(k) for k in keys]
    infos: List[dict] = [{} for _ in range(n)]

    todo = [i for i in range(n) if vecs[i] is None]
    if todo:
        print(f"[embgate] {encoder}/crop={'on' if crop_on else 'off'}: encode {len(todo)}/{n} ảnh",
              flush=True)
    bs = max(1, cfg.batch_size)
    for s in range(0, len(todo), bs):
        chunk = todo[s:s + bs]
        imgs = []
        for i in chunk:
            im, infos[i] = get_crop(str(paths[i]), subjects[i], cfg, crop_on, models, bboxes[i])
            imgs.append(im)
        X = models.encoder(encoder).encode(imgs)
        for i, v in zip(chunk, X):
            cache.put(keys[i], v)
            vecs[i] = v
    # crop info cho ảnh lấy từ cache (đọc json, không chạy detector)
    for i in range(n):
        if not infos[i]:
            if not crop_on or cfg.crop.detector == "none":
                infos[i] = {"crop_status": "off"}
            else:
                hit = CropStore(cfg.path("cache_dir"), cfg.crop.key(True)).load(keys[i])
                infos[i] = hit[1] if hit else {"crop_status": "unknown"}
    return np.stack(vecs).astype(np.float32), infos


def content_hashes(paths: Sequence[str]) -> List[str]:
    from .cache import file_sha1
    return [file_sha1(str(p)) for p in paths]


def stable_seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)
