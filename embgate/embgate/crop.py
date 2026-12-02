"""Cắt vùng chủ thể bằng bộ phát hiện mở theo text (design mục 3.1).

- Truy vấn lấy từ config.crop.slot_query[subject_id] (thiếu thì "default").
- Chọn box điểm cao nhất, nới thêm `expand` (10%) mỗi phía; không có box -> ảnh gốc,
  crop_status=fallback.
- Ảnh crop lưu ở <cache_dir>/crops/<crop_key>/<image_key>.jpg (+ .json) để soi lại bằng mắt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

Box = Tuple[float, float, float, float]


class Detector:
    def detect(self, img: Image.Image, queries: List[str]) -> List[Tuple[float, Box, str]]:
        raise NotImplementedError


class GroundingDINO(Detector):
    def __init__(self, model_id: str, device: str, threshold: float):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.threshold = threshold

    def detect(self, img, queries):
        text = " ".join(q.lower().strip().rstrip(".") + "." for q in queries)
        inp = self.processor(images=img, text=text, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inp)
        kw = dict(target_sizes=[img.size[::-1]], text_threshold=self.threshold)
        try:   # transformers >= 4.51 đổi box_threshold -> threshold
            r = self.processor.post_process_grounded_object_detection(
                out, inp.input_ids, threshold=self.threshold, **kw)[0]
        except TypeError:
            r = self.processor.post_process_grounded_object_detection(
                out, inp.input_ids, box_threshold=self.threshold, **kw)[0]
        labels = r.get("text_labels", r.get("labels"))
        return [(float(s), tuple(map(float, b.tolist())), str(l))
                for s, b, l in zip(r["scores"], r["boxes"], labels)]


class OWLv2(Detector):
    def __init__(self, model_id: str, device: str, threshold: float):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.threshold = threshold

    def detect(self, img, queries):
        inp = self.processor(text=[queries], images=img, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model(**inp)
        # OWLv2 pad ảnh thành hình vuông -> box tính theo cạnh dài
        side = max(img.size)
        r = self.processor.post_process_object_detection(
            out, threshold=self.threshold, target_sizes=[(side, side)])[0]
        return [(float(s), tuple(map(float, b.tolist())), queries[int(l)])
                for s, b, l in zip(r["scores"], r["boxes"], r["labels"])]


class YOLOE(Detector):
    """Dùng lại YOLOE như crop_yoloe.py (ultralytics, .venv-geneval)."""

    def __init__(self, weights: str, device: str, threshold: float):
        from ultralytics import YOLOE as _Y
        self.model = _Y(weights)
        self.model.to(device)
        self.threshold = threshold
        self._vocab = None

    def detect(self, img, queries):
        if queries != self._vocab:
            self.model.set_classes(queries, self.model.get_text_pe(queries))
            self._vocab = list(queries)
        r = self.model.predict(img, conf=self.threshold, verbose=False)[0]
        return [(float(r.boxes.conf[i]), tuple(map(float, r.boxes.xyxy[i].tolist())),
                 r.names[int(r.boxes.cls[i])]) for i in range(len(r.boxes))]


def build_detector(cfg) -> Optional[Detector]:
    c = cfg.crop
    if c.detector == "none":
        return None
    defaults = {"grounding_dino": "IDEA-Research/grounding-dino-base",
                "owlv2": "google/owlv2-base-patch16-ensemble"}
    mid = c.detector_ids.get(c.detector) or defaults.get(c.detector)
    if mid is None:
        raise ValueError(f"crop.detector_ids.{c.detector} chưa khai báo")
    cls = {"grounding_dino": GroundingDINO, "owlv2": OWLv2, "yoloe": YOLOE}[c.detector]
    return cls(mid, cfg.device, c.box_threshold)


def expand_box(box: Box, W: int, H: int, expand: float) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * expand, (y1 - y0) * expand
    return (max(0, int(x0 - dx)), max(0, int(y0 - dy)),
            min(W, int(round(x1 + dx))), min(H, int(round(y1 + dy))))


def crop_subject(img: Image.Image, det: Optional[Detector], queries: List[str],
                 expand: float = 0.10) -> Tuple[Image.Image, dict]:
    img = img.convert("RGB")
    W, H = img.size
    dets = det.detect(img, queries) if det is not None else []
    dets = [d for d in dets if d[1][2] - d[1][0] >= 2 and d[1][3] - d[1][1] >= 2]
    if not dets:
        return img, {"crop_status": "fallback", "box": [0, 0, W, H], "score": None, "label": None}
    score, box, label = max(dets, key=lambda d: d[0])
    b = expand_box(box, W, H, expand)
    return img.crop(b), {"crop_status": "ok", "box": list(b), "score": round(score, 4),
                         "label": label}


def parse_bbox(s) -> Optional[Box]:
    """Cột bbox 'x0,y0,x1,y1' trong manifest (tuỳ chọn)."""
    if s is None or (isinstance(s, float)) or str(s).strip() == "":
        return None
    v = [float(t) for t in str(s).split(",")]
    if len(v) != 4:
        raise ValueError(f"bbox sai định dạng: {s!r}")
    return tuple(v)


class CropStore:
    """Cache ảnh crop + thông tin crop, khoá theo image_key (đã gồm hash truy vấn)."""

    def __init__(self, cache_dir, crop_key: str):
        self.dir = Path(cache_dir) / "crops" / crop_key
        self.dir.mkdir(parents=True, exist_ok=True)

    def load(self, key: str):
        j = self.dir / f"{key}.json"
        if not j.exists():
            return None
        info = json.loads(j.read_text())
        return Image.open(self.dir / f"{key}.jpg").convert("RGB"), info

    def save(self, key: str, img: Image.Image, info: dict) -> None:
        img.save(self.dir / f"{key}.jpg", quality=92)
        (self.dir / f"{key}.json").write_text(json.dumps(info))
