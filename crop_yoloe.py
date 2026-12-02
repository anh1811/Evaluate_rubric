#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Crop YOLOE vùng chủ thể, 15 concept, các sheet hanhlt87.
Vocab detect theo nhóm chủ đề; mask confident nhất trong nhóm, fallback
person-top-60%, cuối cùng fallback nguyên ảnh.

Cách chạy (mobileclip2_b.ts đã nằm trong ./weights nên không phụ thuộc CWD):
    .venv-geneval/bin/python crop_yoloe.py gemini_long
    .venv-geneval/bin/python crop_yoloe.py gemini_short ideogram_long ...
Output: output/hanhlt87/yoloe/crops_<tên-sheet>/ + crops_<tên-sheet>_meta.json
Chọn GPU qua env: YOLOE_DEVICE=cuda:1 (mặc định cuda:1)."""
import sys, os, re, csv, json, glob, unicodedata
sys.path.insert(0, "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/CLIP-main")

import torch
from PIL import Image

MODELS = "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/models"
BASE = "/workspace/genai/anhnn99/evaluation_image"
ROOT = f"{BASE}/hanhlt87-evaluation"
DEVICE = os.environ.get("YOLOE_DEVICE", "cuda:1")
SHEET_DIR = {
    "gemini_long": "gemini_long", "gemini_short": "gemini_short",
    "qwen_image_long": "qwen_image_long", "qwen_image_short": "qwen_image_short",
    "ideogram_long": "AIO_ideogram_long_enhance_caption",
    "ideogram_short": "AIO_ideogram_short_enhance_caption",
}

SHEETS = sys.argv[1:] or ["gemini_long"]
tag = "_".join(SHEETS) if len(SHEETS) < 5 else "5sheets"
OUT = f"{BASE}/output/hanhlt87/yoloe/crops_{tag}"
os.makedirs(OUT, exist_ok=True)

# vocab + nhóm class ưu tiên theo concept
# CFG = {
#     # garments: ưu tiên clothes/dress
#     "ao_dai":        (["person", "dress", "long dress", "robe"], ["dress", "robe", "long dress"]),
#     "ao_dai_nam":    (["person", "robe", "long dress", "dress"], ["robe", "dress", "long dress"]),
#     "ao_ba_ba":      (["person", "blouse", "shirt", "dress"], ["blouse", "shirt"]),
#     "ao_giao_linh":  (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
#     "ao_ngu_than":   (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
#     "ao_tu_than":    (["person", "coat", "robe", "dress"], ["coat", "robe", "dress"]),
#     "ao_nhat_binh":  (["person", "robe", "dress", "long dress"], ["robe", "dress", "long dress"]),
#     "yem":           (["person", "blouse", "shirt", "dress"], ["blouse", "shirt"]),
#     # headwear
#     "non_la":        (["hat", "conical hat", "person"], ["hat", "conical hat"]),
#     "non_quai_thao": (["hat", "person"], ["hat"]),
#     "khan_mo_qua":   (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
#     "khan_ran":      (["scarf", "headscarf", "person"], ["scarf", "headscarf"]),
#     "khan_van":      (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
#     "khan_xep":      (["headscarf", "hat", "scarf", "person"], ["headscarf", "hat", "scarf"]),
#     # footwear
#     "guoc_moc":      (["person", "shoe", "sandal", "footwear"], ["shoe", "sandal", "footwear"]),
# }

CFG = {
    # garments
    "ao_dai":        (["person", "long dress", "tunic", "robe", "dress"], ["long dress", "tunic", "robe", "dress"]),
    "ao_dai_nam":    (["person", "robe", "tunic", "long dress", "coat"], ["robe", "tunic", "long dress", "coat"]),
    "ao_ba_ba":      (["person", "blouse", "shirt", "tunic"], ["blouse", "shirt", "tunic"]),
    "ao_giao_linh":  (["person", "robe", "kimono", "long dress"], ["robe", "kimono", "cloak"]),
    "ao_ngu_than":   (["person", "robe", "tunic", "long dress", "dress"], ["robe", "tunic", "long dress"]),
    "ao_tu_than":    (["person", "coat", "robe", "cloak", "cardigan"], ["coat", "robe", "cloak", "cardigan"]),
    "ao_nhat_binh":  (["person", "robe", "cloak", "coat", "kimono"], ["robe", "cloak", "coat"]),
    "yem":           (["person", "halter top", "camisole", "apron", "bodice"], ["halter top", "camisole", "apron", "bodice"]),
    
    # headwear
    "non_la":        (["conical hat", "straw hat", "hat", "person"], ["conical hat", "straw hat", "hat"]),
    "non_quai_thao": (["wide-brimmed hat", "flat hat", "straw hat", "hat", "person"], ["wide-brimmed hat", "flat hat", "straw hat", "hat"]),
    "khan_mo_qua":   (["headscarf", "hood", "bandana", "scarf", "person"], ["headscarf", "hood", "bandana"]),
    "khan_ran":      (["scarf", "neckerchief", "bandana", "headscarf", "person"], ["scarf", "neckerchief", "bandana"]),
    "khan_van":      (["turban", "headband", "headscarf", "hat", "person"], ["turban", "headband", "headscarf"]),
    "khan_xep":      (["turban", "hat", "headpiece", "headband", "person"], ["turban", "hat", "headpiece"]),
    
    # footwear
    "guoc_moc":      (["person", "clog", "sandal", "slipper", "shoe"], ["clog", "sandal", "slipper", "shoe"]),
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
    if sheet in SHEETS:
        pairs.setdefault((sheet, d["image_file"]), []).append(d["human_mean"])

from ultralytics import YOLOE
model = YOLOE(f"{MODELS}/yoloe-26l-seg.pt")
model.to(DEVICE)

_todo = {}
for (sheet, image_file), hs in sorted(pairs.items()):
    stem = image_file.rsplit(".", 1)[0]
    cname = stem.split("_")[0]
    cid = CONCEPT_OF_STEM.get(cname)
    if not cid:
        continue
    path = os.path.join(ROOT, SHEET_DIR[sheet], image_file)
    m = re.search(r"_(\d{2})(?:[_.]|$)", stem)
    nn = m.group(1) if m else "00"
    _todo.setdefault(cid, []).append((sheet, nn, path, sum(hs)/len(hs), stem))

meta = {}
cache_vocab = None
for cid, items in _todo.items():
    vocab, prios = CFG[cid]
    if vocab != cache_vocab:
        model.set_classes(vocab, model.get_text_pe(vocab))
        cache_vocab = vocab
    print(f"[{cid}] {len(items)} ảnh", flush=True)
    for sheet, nn, path, hm, stem in items:
        outp = os.path.join(OUT, f"{sheet}_{cid}_{nn}.jpg")
        r = model.predict(path, conf=0.15, verbose=False)[0]
        H, W = r.orig_shape
        det = [(float(r.boxes.conf[i]), i, r.names[int(r.boxes.cls[i])])
               for i in range(len(r.boxes))]
        pick, method, src, conf_ = None, None, None, None
        pri = [x for x in det if x[2] in prios and r.masks is not None]
        if pri:
            conf_, i, src = max(pri)
            pick = r.masks.data[i]; method = f"mask:{src}"
        else:
            per = [x for x in det if x[2] == "person"]
            if per:
                conf_, i, src = max(per)
                x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].tolist())
                # y1 = max(0, y1 - int((y2-y1)*0.60))
                # box = [x1, y1, x2, int(y1 + (y2-y1)*0.45)]
                box = [x1, y1, x2, y2]
                method = "person_top60"
                pick = None
        if pick is not None:
            ys, xs = torch.nonzero(pick, as_tuple=True)
            if pick.shape[0] != H:
                sx, sy = W/pick.shape[1], H/pick.shape[0]
                xs = (xs.float()*sx).long(); ys = (ys.float()*sy).long()
            x1, x2 = int(xs.min()), int(xs.max()); y1, y2 = int(ys.min()), int(ys.max())
        elif method == "person_top60":
            x1, y1, x2, y2 = box
        else:
            # không detect gì: dùng nguyên ảnh
            Image.open(path).convert("RGB").save(outp, quality=90)
            meta[f"{sheet}|{cid}|{nn}"] = {"method": "whole_image", "human": hm, "stem": stem}
            print(f"  {sheet:16s} {cid:14s} {nn} NO-DET whole_image", flush=True)
            continue
        # footwear: pad ít, garment: pad vừa
        if cid == "guoc_moc":
            px, py_ = 0.25, 0.25
        else:
            px, py_ = 0.25, 0.25
        padx, pady = int((x2-x1)*px), int((y2-y1)*py_)
        x1, y1 = max(0, x1-padx), max(0, y1-pady)
        x2, y2 = min(W, x2+padx), min(H, y2+pady)
        Image.open(path).convert("RGB").crop((x1, y1, x2, y2)).save(outp, quality=90)
        meta[f"{sheet}|{cid}|{nn}"] = {"method": method, "src": src, "conf": round(conf_, 3),
                                       "crop_box": [x1, y1, x2, y2], "human": hm, "stem": stem}
        print(f"  {sheet:16s} {cid:14s} {nn} {method:18s} {str(src):12s} {conf_ if conf_ else 0:.2f}", flush=True)

json.dump(meta, open(os.path.join(os.path.dirname(OUT), f"crops_{tag}_meta.json"), "w"),
          ensure_ascii=False, indent=1)
print("[done]", len(meta), "crops ->", OUT)
