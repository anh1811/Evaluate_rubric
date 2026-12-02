"""Đọc + kiểm config.yaml, rubric và danh sách chủ thể dễ nhầm.

Chạy được với pydantic v1 và v2. Thiếu file bắt buộc -> dừng với lỗi rõ ràng (không đoán dữ liệu).
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from pydantic import BaseModel, validator


class Paths(BaseModel):
    reference_dir: Optional[str] = "../reference"   # <reference_dir>/<keyword>/*.jpg
    gallery_manifest: str = "data/manifest_gallery.csv"
    eval_manifest: str = "data/manifest_eval.csv"
    rubric: str = "../rubric_trang_phuc.json"
    confusables: Optional[str] = "confusables.yaml"
    splits: str = "splits.yaml"
    cache_dir: str = "cache/"
    results_dir: str = "results/"


class CropCfg(BaseModel):
    detector: str = "grounding_dino"
    detector_ids: Dict[str, str] = {}
    box_threshold: float = 0.15
    expand: float = 0.10
    mask_bg: bool = False
    slot_query: Dict[str, List[str]] = {"default": ["person"]}

    @validator("detector")
    def _det(cls, v):
        ok = {"grounding_dino", "owlv2", "yoloe", "none"}
        if v not in ok:
            raise ValueError(f"crop.detector phải thuộc {ok}, nhận {v!r}")
        return v

    @validator("mask_bg")
    def _mask(cls, v):
        if v:
            raise ValueError("crop.mask_bg=true chưa hỗ trợ trong v0.1 (cần SAM)")
        return v

    def queries(self, subject_id: str) -> List[str]:
        return self.slot_query.get(subject_id) or self.slot_query.get("default", ["person"])

    def key(self, on: bool) -> str:
        """Khoá cache cho cấu hình crop. crop=off luôn là 'off'."""
        if not on or self.detector == "none":
            return "off"
        blob = json.dumps({"d": self.detector, "id": self.detector_ids.get(self.detector),
                           "t": self.box_threshold, "e": self.expand, "q": self.slot_query},
                          sort_keys=True)
        return f"{self.detector}-{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


class ScorerCfg(BaseModel):
    methods: List[str] = ["topm", "knn", "prototype", "linprobe"]
    k: int = 5
    m: int = 3
    tau: float = 0.05
    balance: bool = True
    candidates: str = "confusables"

    @validator("methods", each_item=True)
    def _m(cls, v):
        if v not in {"topm", "knn", "prototype", "linprobe"}:
            raise ValueError(f"scorer không hợp lệ: {v}")
        return v

    @validator("candidates")
    def _c(cls, v):
        if v not in {"confusables", "all"}:
            raise ValueError("scorer.candidates phải là confusables | all")
        return v


class GateCfg(BaseModel):
    max_false_reject: float = 0.02
    # cấu hình dùng cho EmbGate (adapter rubric_judge) — điền sau khi chốt trên dev
    encoder: Optional[str] = None
    crop_on: bool = True
    method: Optional[str] = None
    tau_far: Optional[float] = None
    delta: Optional[float] = None


class BootCfg(BaseModel):
    reps: int = 5000
    seed: int = 0


class LabelCfg(BaseModel):
    wrong_max: float = 1.0
    ok_min: float = 1.5


class Config(BaseModel):
    paths: Paths = Paths()
    encoders: List[str] = ["siglip2", "dinov2", "aimv2"]
    encoder_ids: Dict[str, str] = {}
    device: str = "cuda:0"
    dtype: str = "bf16"
    batch_size: int = 32
    crop: CropCfg = CropCfg()
    scorer: ScorerCfg = ScorerCfg()
    gate: GateCfg = GateCfg()
    min_per_class: int = 5
    min_per_class_probe: int = 10
    near_dup_sim: float = 0.95
    leak_sim: float = 0.97
    loo_stop_acc: float = 0.80
    e5_sizes: List[int] = [1, 2, 5, 10, 25, 50]
    e5_seeds: int = 5
    bootstrap: BootCfg = BootCfg()
    labels: LabelCfg = LabelCfg()
    final: bool = False

    # thư mục chứa config (không đọc từ yaml)
    root: str = "."

    def path(self, name: str) -> Path:
        p = getattr(self.paths, name)
        if p is None:
            return None
        p = Path(p)
        return p if p.is_absolute() else (Path(self.root) / p).resolve()


def _parse(model, data):
    return model.model_validate(data) if hasattr(model, "model_validate") else model.parse_obj(data)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không thấy config: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data["root"] = str(path.parent.resolve())
    return _parse(Config, data)


def require(p: Path, what: str) -> Path:
    if p is None or not Path(p).exists():
        raise FileNotFoundError(
            f"Thiếu {what}: {p}. Kiểm lại paths trong config.yaml (không tự tạo dữ liệu thay thế).")
    return Path(p)


# ---------------- chủ thể dễ nhầm ----------------
@dataclass
class Subjects:
    """confusables(t) và accept_as_correct(t) cho mọi chủ thể đã biết."""
    confusables: Dict[str, List[str]] = field(default_factory=dict)
    accept: Dict[str, List[str]] = field(default_factory=dict)

    def conf(self, t: str) -> List[str]:
        return list(self.confusables.get(t, []))

    def correct(self, t: str) -> set:
        return {t, *self.accept.get(t, [])}

    def group(self, t: str) -> List[str]:
        """{t} ∪ accept(t) ∪ confusables(t), giữ thứ tự, không trùng."""
        out = [t]
        for c in self.accept.get(t, []) + self.conf(t):
            if c not in out:
                out.append(c)
        return out

    def wrong_confusables(self, t: str) -> set:
        return set(self.conf(t)) - self.correct(t)


def load_subjects(cfg: Config) -> Subjects:
    """Trang phục lấy từ rubric (concepts[].confusables, accept_as_correct);
    nhóm khác trộn thêm từ confusables.yaml (dạng {id: {confusables: [...], accept_as_correct: [...]}})."""
    s = Subjects()
    rub = require(cfg.path("rubric"), "rubric_trang_phuc.json")
    rubric = json.loads(rub.read_text(encoding="utf-8"))
    for c in rubric.get("concepts", []):
        s.confusables[c["id"]] = list(c.get("confusables", []))
        s.accept[c["id"]] = list(c.get("accept_as_correct", []))
    extra = cfg.path("confusables")
    if extra is not None and extra.exists():
        y = yaml.safe_load(extra.read_text(encoding="utf-8")) or {}
        for sid, v in y.items():
            if sid in s.confusables:
                warnings.warn(f"confusables.yaml ghi đè chủ thể {sid} đã có trong rubric")
            s.confusables[sid] = list((v or {}).get("confusables", []))
            s.accept[sid] = list((v or {}).get("accept_as_correct", []))
    return s


def load_splits(cfg: Config) -> Dict[str, List[str]]:
    p = require(cfg.path("splits"), "splits.yaml (tạo bằng scripts/import_177.py)")
    y = yaml.safe_load(p.read_text(encoding="utf-8"))
    return {"dev": list(y.get("dev", [])), "test": list(y.get("test", []))}
