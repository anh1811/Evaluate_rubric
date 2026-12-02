"""Encoder ảnh: encode(list[PIL.Image]) -> np.ndarray[n, d] đã chuẩn hoá L2.

torch/transformers chỉ import khi tạo encoder, để test và phần thống kê chạy không cần GPU.
"""
from __future__ import annotations

from typing import List

import numpy as np

DEFAULT_IDS = {
    "siglip2": "google/siglip2-so400m-patch14-384",
    "dinov2": "facebook/dinov2-large",
    "aimv2": "apple/aimv2-large-patch14-224",
}


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


class Encoder:
    name: str
    model_id: str

    def __init__(self, name: str, model_id: str | None = None, device: str = "cuda:0",
                 dtype: str = "bf16", batch_size: int = 32):
        import torch
        self.torch = torch
        self.name = name
        self.model_id = model_id or DEFAULT_IDS[name]
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        if self.device == "cpu":
            self.dtype = torch.float32
        self.batch_size = batch_size
        self._load()

    def _load(self):
        raise NotImplementedError

    def _forward(self, pixel_values):
        raise NotImplementedError

    def encode(self, images: List) -> np.ndarray:
        out = []
        torch = self.torch
        with torch.inference_mode():
            for s in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[s:s + self.batch_size]]
                pv = self.processor(images=batch, return_tensors="pt")["pixel_values"]
                pv = pv.to(self.device, dtype=self.dtype)
                out.append(self._forward(pv).float().cpu().numpy())
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return l2norm(np.concatenate(out))


class SigLIP2(Encoder):
    def _load(self):
        from transformers import AutoModel, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype)
        self.model.to(self.device).eval()

    def _forward(self, pv):
        return self.model.get_image_features(pixel_values=pv)


class DINOv2(Encoder):
    """CLS sau layernorm (pooler_output); mean_patch=True thì ghép thêm mean-pool patch."""
    mean_patch = False

    def _load(self):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype)
        self.model.to(self.device).eval()

    def _forward(self, pv):
        o = self.model(pixel_values=pv)
        cls = o.pooler_output
        if not self.mean_patch:
            return cls
        return self.torch.cat([cls, o.last_hidden_state[:, 1:].mean(1)], dim=-1)


class AIMv2(Encoder):
    """Mean-pool last_hidden_state (AIMv2 không có CLS token)."""

    def _load(self):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(self.model_id, torch_dtype=self.dtype,
                                               trust_remote_code=True)
        self.model.to(self.device).eval()

    def _forward(self, pv):
        o = self.model(pixel_values=pv)
        h = o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]
        return h.mean(1)


REGISTRY = {"siglip2": SigLIP2, "dinov2": DINOv2, "aimv2": AIMv2}


def build_encoder(name: str, cfg) -> Encoder:
    if name not in REGISTRY:
        raise ValueError(f"encoder không hỗ trợ: {name} (có: {list(REGISTRY)})")
    return REGISTRY[name](name, cfg.encoder_ids.get(name), device=cfg.device,
                          dtype=cfg.dtype, batch_size=cfg.batch_size)
