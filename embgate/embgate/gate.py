"""Quyết định MỘT CHIỀU (design mục 3.4).

    REJECT_FAR        nếu nn_sim < τ_far
    REJECT_CONFUSABLE nếu pred_class ∈ confusables(t) \\ correct(t) và margin < −δ
    PASS_TO_VLM       còn lại

Không có trạng thái ACCEPT: ảnh gần cụm đúng chỉ có nghĩa là chưa bị loại.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import Subjects
from .scorers import Gallery, raw_scores, softmax_scores, temperature

REJECT_FAR = "REJECT_FAR"
REJECT_CONFUSABLE = "REJECT_CONFUSABLE"
PASS_TO_VLM = "PASS_TO_VLM"
DECISIONS = (REJECT_FAR, REJECT_CONFUSABLE, PASS_TO_VLM)


@dataclass
class GateResult:
    target: str
    method: str
    p_target: float                 # = emb_score
    margin: float                   # max_{correct} s_c − max_{wrong} s_c (NaN nếu không có lớp sai)
    pred_class: Optional[str]
    nn_sim: float                   # độ giống lớn nhất với bất kỳ ảnh nào trong kho
    neighbors: List[dict] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    probs: Dict[str, float] = field(default_factory=dict)
    candidates_missing: List[str] = field(default_factory=list)
    decision: str = PASS_TO_VLM
    applicable: bool = True         # False: scorer không chấm được (vd linprobe thiếu ảnh)

    @property
    def emb_score(self) -> float:
        return self.p_target

    def to_dict(self) -> dict:
        d = asdict(self)
        d["emb_score"] = self.p_target
        return d


def candidate_set(target: str, subjects: Subjects, gallery_classes: Sequence[str],
                  mode: str = "confusables") -> List[str]:
    if mode == "all":
        return sorted(set(gallery_classes) | {target})
    return subjects.group(target)


def neighbors(gal: Gallery, x: np.ndarray, n: int = 5, exclude: Optional[int] = None):
    sims = gal.X @ x
    if exclude is not None:
        sims = sims.copy()
        sims[exclude] = -np.inf
    order = np.argsort(-sims)[:n]
    nbs = [{"path": str(gal.paths[i]), "label": str(gal.labels[i]), "sim": float(sims[i])}
           for i in order if np.isfinite(sims[i])]
    return (float(sims[order[0]]) if len(order) and np.isfinite(sims[order[0]]) else float("nan")), nbs


def evaluate(gal: Gallery, x: np.ndarray, target: str, subjects: Subjects, method: str, *,
             k=5, m=3, tau=0.05, balance=True, min_per_class_probe=10,
             candidates="confusables", exclude: Optional[int] = None) -> GateResult:
    """Điểm liên tục cho một ảnh; decision mặc định PASS_TO_VLM (gán sau bằng decide())."""
    cands = candidate_set(target, subjects, gal.classes, candidates)
    nn_sim, nbs = neighbors(gal, x, 5, exclude)
    s = raw_scores(method, gal, x, cands, k=k, m=m, tau=tau, balance=balance,
                   min_per_class_probe=min_per_class_probe, exclude=exclude)
    missing = [c for c in cands if s is None or c not in s]
    if s is None:
        return GateResult(target, method, float("nan"), float("nan"), None, nn_sim, nbs,
                          candidates_missing=missing, applicable=False)
    p = softmax_scores(s, temperature(method, tau))
    correct = subjects.correct(target)
    p_t = float(sum(v for c, v in p.items() if c in correct))
    s_ok = [v for c, v in s.items() if c in correct]
    s_bad = [v for c, v in s.items() if c not in correct]
    margin = (max(s_ok) if s_ok else -np.inf) - max(s_bad) if s_bad else float("nan")
    pred = max(p, key=p.get)
    return GateResult(target, method, p_t, float(margin), pred, nn_sim, nbs, s, p, missing)


def decide(r: GateResult, subjects: Subjects, tau_far: Optional[float],
           delta: Optional[float]) -> str:
    """Chỉ trả REJECT_* hoặc PASS_TO_VLM. Ngưỡng None = tắt luật tương ứng."""
    if tau_far is not None and np.isfinite(r.nn_sim) and r.nn_sim < tau_far:
        return REJECT_FAR
    # margin = −inf khi lớp đúng không có ảnh nào trong kho nhưng lớp nhầm thì có; NaN -> không loại
    if (r.applicable and delta is not None
            and r.pred_class in subjects.wrong_confusables(r.target)
            and r.margin < -delta):
        return REJECT_CONFUSABLE
    return PASS_TO_VLM


def calibrate(results: Sequence[GateResult], is_ok: Sequence[bool], subjects: Subjects,
              max_false_reject: float = 0.02) -> dict:
    """Chọn τ_far, δ trên dev sao cho tỉ lệ REJECT trên ảnh ok ≤ max_false_reject.

    Chia đều ngân sách: mỗi luật ≤ max_false_reject/2, rồi kiểm lại tổng (luật hợp).
    τ_far: lớn nhất sao cho nn_sim < τ_far trên ok ≤ budget/2.
    δ:     nhỏ nhất sao cho luật confusable trên ok ≤ budget/2.
    """
    ok = [r for r, o in zip(results, is_ok) if o]
    if not ok:
        raise ValueError("không có ảnh ok trên dev để hiệu chỉnh")
    half = max_false_reject / 2
    nn = np.sort([r.nn_sim for r in ok if np.isfinite(r.nn_sim)])
    kf = int(np.floor(half * len(nn)))
    tau_far = float(nn[kf]) if kf < len(nn) else None
    # biên độ âm của các ảnh ok mà pred là lớp nhầm: δ phải ≥ phân vị tương ứng của −margin
    neg = np.sort([-r.margin for r in ok
                   if r.applicable and r.pred_class in subjects.wrong_confusables(r.target)
                   and np.isfinite(r.margin)])[::-1]
    allowed = int(np.floor(half * len(ok)))
    delta = float(neg[allowed]) if allowed < len(neg) else 0.0
    delta = max(delta, 0.0)
    fr = np.mean([decide(r, subjects, tau_far, delta) != PASS_TO_VLM for r in ok])
    return {"tau_far": tau_far, "delta": delta, "false_reject_dev": float(fr),
            "n_ok": len(ok), "max_false_reject": max_false_reject}


class EmbGate:
    """Adapter cho rubric_judge.py (design mục 8):

        eg = EmbGate.from_config("embgate/config.yaml")
        r = eg.score(image_path, target_subject_id)
        if r.decision.startswith("REJECT"): p_gate = 0.0
    """

    def __init__(self, cfg, gallery: Gallery, subjects: Subjects, encoder: str, crop_on: bool,
                 method: str, tau_far: Optional[float], delta: Optional[float]):
        from .embed import Models
        self.cfg, self.gal, self.subjects = cfg, gallery, subjects
        self.encoder, self.crop_on, self.method = encoder, crop_on, method
        self.tau_far, self.delta = tau_far, delta
        self.models = Models(cfg)

    @classmethod
    def from_config(cls, path: str, encoder: Optional[str] = None, crop_on: Optional[bool] = None,
                    method: Optional[str] = None) -> "EmbGate":
        import pandas as pd
        from .config import load_config, load_subjects, require
        from .embed import Models, embed_rows
        cfg = load_config(path)
        g = cfg.gate
        encoder = encoder or getattr(g, "encoder", None) or cfg.encoders[0]
        crop_on = crop_on if crop_on is not None else bool(getattr(g, "crop_on", True))
        method = method or getattr(g, "method", None) or cfg.scorer.methods[0]
        man = pd.read_csv(require(cfg.path("gallery_manifest"), "manifest_gallery.csv"))
        X, _ = embed_rows(man.image_path.tolist(), man.subject_id.tolist(), cfg, encoder, crop_on,
                          Models(cfg), man.get("bbox"))
        gal = Gallery(X, man.subject_id.tolist(), man.image_path.tolist())
        return cls(cfg, gal, load_subjects(cfg), encoder, crop_on, method, g.tau_far, g.delta)

    def score(self, image_path: str, target: str) -> GateResult:
        from .embed import embed_rows
        X, info = embed_rows([image_path], [target], self.cfg, self.encoder, self.crop_on, self.models)
        sc = self.cfg.scorer
        r = evaluate(self.gal, X[0], target, self.subjects, self.method, k=sc.k, m=sc.m,
                     tau=sc.tau, balance=sc.balance,
                     min_per_class_probe=self.cfg.min_per_class_probe, candidates=sc.candidates)
        r.decision = decide(r, self.subjects, self.tau_far, self.delta)
        return r
