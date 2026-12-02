#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sinh MỌI candidate crop từ YOLOE detections (conf >= 0.2), thay vì chọn 1
như crop_yoloe.py. Mỗi (concept-class, detection) = 1 candidate:
  - mask class ưu tiên (dress/hat/headscarf/...) -> crop theo mask bbox + pad
  - person                        -> crop full person box + margin
Output: crops_<tag>_cand/ + crops_<tag>_cand_meta.json
  meta[sheet|cid|nn] = {candidates: [{cls, conf, crop_box, file}], human, stem}

Cách chạy:
    YOLOE_DEVICE=cuda:1 .venv-geneval/bin/python crop_yoloe_candidates.py gemini_long
"""
import sys, os, re, json, glob
sys.path.insert(0, "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/CLIP-main")

import torch
from PIL import Image
from ultralytics import YOLOE

MODELS = "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/models"
BASE = "/workspace/genai/anhnn99/evaluation_image"
ROOT = f"{BASE}/hanhlt87-evaluation"
tag = sys.argv[1] if len(sys.argv) > 1 else "gemini_long"
DEVICE = os.environ.get("YOLOE_DEVICE", "cuda:1")
OUTDIR = f"{BASE}/output/hanhlt87/yoloe/crops_{tag}_cand"
os.makedirs(OUTDIR, exist_ok=True)
CONF_MIN = 0.2

SHEET_DIR = {
    "gemini_long": "gemini_long", "gemini_short": "gemini_short",
    "qwen_image_long": "qwen_image_long", "qwen_image_short": "qwen_image_short",
    "ideogram_long": "AIO_ideogram_long_enhance_caption",
    "ideogram_short": "AIO_ideogram_short_enhance_caption",
}

# vocab vẫn theo nhóm; class thành candidate = vocab entries (person + priority)
CFG = {
    "ao_dai":        (["person", "dress", "long dress", "robe"], ["dress", "robe", "long dress"]),
    "ao_dai_nam":    (["person", "robe", "long dress", "dress"], ["robe", "dress", "long dress"]),
    "ao_ba_ba":      (["person", "blouse", "shirt", "dress"], ["blouse", "shirt"]),
    "ao_giao_linh":  (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
    "ao_ngu_than":   (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
    "ao_tu_than":    (["person", "coat", "robe", "dress"], ["coat", "robe", "dress"]),
    "ao_nhat_binh":  (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
    "yem":           (["person", "blouse", "shirt", "dress"], ["blouse", "shirt"]),
    "non_la":        (["hat", "conical hat", "person"], ["hat", "conical hat"]),
    "non_quai_thao": (["hat", "person"], ["hat"]),
    "khan_mo_qua":   (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
    "khan_ran":      (["scarf", "headscarf", "person"], ["scarf", "headscarf"]),
    "khan_van":      (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
    "khan_xep":      (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
    "guoc_moc":      (["person", "shoe", "sandal", "footwear"], ["shoe", "sandal", "footwear"]),
}
CONCEPT_OF_STEM = {
    "Áo dài": "ao_dai", "Áo dài nam": "ao_dai_nam", "Áo bà ba": "ao_ba_ba",
    "Áo giao lĩnh": "ao_giao_linh", "Áo ngũ thân": "ao_ngu_than",
    "Áo tứ thân": "ao_tu_than", "Áo Nhật Bình": "ao_nhat_binh",
    "Yếm": "yem", "Nón lá": "non_la", "Nón quai thao": "non_quai_thao",
    "Khăn mỏ quạ": "khan_mo_qua", "Khăn rằn": "khan_ran",
    "Khăn vấn": "khan_van", "Khăn xếp": "khan_xep", "Guốc mộc": "guoc_moc",
}

# (sheet, image_file, human, concept) từ pairs
pairs = {}
for f in sorted(glob.glob(f"{BASE}/output/hanhlt87/pairs/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    sheet = os.path.basename(f).split("__")[0]
    if sheet == tag:
        pairs.setdefault(d["image_file"], []).append(d["human_mean"])

model = YOLOE(f"{MODELS}/yoloe-26l-seg.pt")
model.to(DEVICE)

_todo = {}
for image_file, hs in sorted(pairs.items()):
    stem = image_file.rsplit(".", 1)[0]
    cid = CONCEPT_OF_STEM.get(stem.split("_")[0])
    if not cid:
        continue
    path = os.path.join(ROOT, SHEET_DIR[tag], image_file)
    m = re.search(r"_(\d{2})(?:[_.]|$)", stem)
    nn = m.group(1) if m else "00"
    _todo.setdefault(cid, []).append((nn, path, sum(hs)/len(hs), stem))

meta = {}
cache_vocab = None
for cid, items in _todo.items():
    vocab, prios = CFG[cid]
    prio_set = set(prios)
    if vocab != cache_vocab:
        model.set_classes(vocab, model.get_text_pe(vocab))
        cache_vocab = vocab
    print(f"[{cid}] {len(items)} ảnh", flush=True)
    for nn, path, hm, stem in items:
        r = model.predict(path, conf=CONF_MIN, verbose=False)[0]
        H, W = r.orig_shape
        cands = []
        for i in range(len(r.boxes)):
            src = r.names[int(r.boxes.cls[i])]
            conf_ = float(r.boxes.conf[i])
            if src == "person":
                x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].tolist())  # full box
                px, py_ = (0.25, 0.25) if cid == "guoc_moc" else (0.35, 0.45)
            else:
                if r.masks is None:
                    continue
                if src not in prio_set:
                    continue
                mask = r.masks.data[i]
                ys, xs = torch.nonzero(mask, as_tuple=True)
                if mask.shape[0] != H:
                    sx, sy = W/mask.shape[1], H/mask.shape[0]
                    xs = (xs.float()*sx).long(); ys = (ys.float()*sy).long()
                x1, x2 = int(xs.min()), int(xs.max()); y1, y2 = int(ys.min()), int(ys.max())
                px, py_ = 0.35, 0.45
            padx, pady = int((x2-x1)*px), int((y2-y1)*py_)
            x1, y1 = max(0, x1-padx), max(0, y1-pady)
            x2, y2 = min(W, x2+padx), min(H, y2+pady)
            if x2-x1 < 100 or y2-y1 < 100:   # crop quá nhỏ không dùng
                continue
            fname = f"{tag}_{cid}_{nn}_c{len(cands):02d}.jpg"
            Image.open(path).convert("RGB").crop((x1, y1, x2, y2)).save(
                os.path.join(OUTDIR, fname), quality=90)
            cands.append({"cls": src, "conf": round(conf_, 3),
                          "crop_box": [x1, y1, x2, y2], "file": fname})
        if not cands:  # fallback: không detection nào -> dùng nguyên ảnh
            fname = f"{tag}_{cid}_{nn}_c00.jpg"
            Image.open(path).convert("RGB").save(os.path.join(OUTDIR, fname), quality=90)
            cands.append({"cls": "full_image", "conf": 0.0,
                          "crop_box": [0, 0, W, H], "file": fname})
        meta[f"{tag}|{cid}|{nn}"] = {"candidates": cands, "human": hm, "stem": stem}
        print(f"  {cid:14s} {nn} {len(cands):2d} candidates", flush=True)

json.dump(meta, open(f"{OUTDIR}/../crops_{tag}_cand_meta.json", "w"),
          ensure_ascii=False, indent=1)
total = sum(len(v["candidates"]) for v in meta.values())
print(f"[done] {total} candidates / {len(meta)} ảnh -> {OUTDIR}")
