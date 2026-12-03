#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""3.2 DESIGN_crop_two_tier.md — crop hai tầng, KHÔNG dùng điểm giám khảo.

Mỗi ảnh: YOLOE query = [host (từ host_cache), DEFINE[cid]]. K = count (null->1).
  count>=4 (đám đông): đường 1 trên mọi host (tối đa 3) -> 2 -> 4 (không crop host)
  count<=3: H = K host nổi bật nhất
    Đường 1: mỗi host trong H một khung vật conf cao nhất (tâm trong host nới HOST_PAD hoặc IoA>=0.5)
    Đường 2: vật conf cao nhất toàn ảnh, conf >= TAU_ITEM
    Đường 3: crop từng host trong H
    Đường 4: nguyên ảnh
prominence = area_frac × conf (thua -> gần tâm ảnh hơn). IoA = giao / diện tích vật.

Output: crops_<tag>_2tier/ + crops_<tag>_2tier_meta.json (ghi dần, chạy lại tiếp được)
meta[sheet|cid|nn] = {crop_file, crop_box, crop_source, host, host_count_prompt,
 host_boxes_found, item_cls, item_conf, human, stem}

Cách chạy:
    YOLOE_DEVICE=cuda:1 .venv-geneval/bin/python crop_two_tier.py gemini_long
"""
import sys, os, re, json, glob, html
sys.path.insert(0, "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/CLIP-main")

import torch
from PIL import Image
from ultralytics import YOLOE

MODELS = "/workspace/genai/Caption_new_testing/caption_text_to_image_pipeline/models"
BASE = "/workspace/genai/anhnn99/evaluation_image"
ROOT = f"{BASE}/hanhlt87-evaluation"
tag = sys.argv[1] if len(sys.argv) > 1 else "gemini_long"
DEVICE = os.environ.get("YOLOE_DEVICE", "cuda:1")
OUTDIR = f"{BASE}/output/hanhlt87/yoloe/crops_{tag}_2tier"
META = f"{BASE}/output/hanhlt87/yoloe/crops_{tag}_2tier_meta.json"
os.makedirs(OUTDIR, exist_ok=True)
CONF_MIN = 0.2          # ngưỡng detection
TAU_ITEM = 0.4          # τ_item đường 2 (0.4 từ thí nghiệm crop_tau04.py — sửa loại-nhầm, không tạo lọt mới)
IOA_MIN = 0.5
HOST_PAD = 0.25         # nới khung host khi ghép vật (điều kiện tâm)
MIN_SIDE = 100          # cạnh tối thiểu của crop cuối
MAX_CROPS = 3

SHEET_DIR = {
    "gemini_long": "gemini_long", "gemini_short": "gemini_short",
    "qwen_image_long": "qwen_image_long", "qwen_image_short": "qwen_image_short",
    "ideogram_long": "AIO_ideogram_long_enhance_caption",
    "ideogram_short": "AIO_ideogram_short_enhance_caption",
}
DEFINE = {
    "ao_dai": "a long fitted tunic with a high mandarin collar, side slits from the waist, worn over flowing trousers",
    "ao_dai_nam": "a straight boxy long tunic for men with a stand-up collar, worn over trousers",
    "ao_ba_ba": "a hip-length blouse with a row of buttons down the center front and short side slits",
    "ao_giao_linh": "a robe whose two front collar flaps cross over each other, closed with buttons along the side seam",
    "ao_ngu_than": "a layered five-panel tunic with a stand-up collar and multiple layers of flaps",
    "ao_tu_than": "a four-panel tunic with an outer jacket open in front over an inner yem blouse and a silk waistband",
    "ao_nhat_binh": "a square-necked ceremonial gown with fitted bodice and wide sleeves",
    "yem": "a traditional Vietnamese halter-neck undergarment blouse with a square or diamond front panel and straps tied behind the neck",
    "non_la": "a conical hat with a pointed top made of layered palm leaves",
    "non_quai_thao": "a hat with a very wide circular brim, nearly flat like a tray, with only a slight rise in the middle",
    "khan_mo_qua": "a dark scarf wrapped around the head with a pointed peak standing up over the forehead like a crow's beak",
    "khan_ran": "a long narrow scarf with a small checkered pattern wrapped around the neck or head",
    "khan_van": "a long soft scarf wrapped around the head in layers",
    "khan_xep": "a folded scarf wrapped around the head with visible folded pleats stacked on top",
    "guoc_moc": "a pair of wooden sandals with a flat sole held by a V-shaped strap between the big toe and second toe",
}
CONCEPT_OF_STEM = {
    "Áo dài": "ao_dai", "Áo dài nam": "ao_dai_nam", "Áo bà ba": "ao_ba_ba",
    "Áo giao lĩnh": "ao_giao_linh", "Áo ngũ thân": "ao_ngu_than",
    "Áo tứ thân": "ao_tu_than", "Áo Nhật Bình": "ao_nhat_binh",
    "Yếm": "yem", "Nón lá": "non_la", "Nón quai thao": "non_quai_thao",
    "Khăn mỏ quạ": "khan_mo_qua", "Khăn rằn": "khan_ran",
    "Khăn vấn": "khan_van", "Khăn xếp": "khan_xep", "Guốc mộc": "guoc_moc",
}


def pad_box(x1, y1, x2, y2, W, H, cid):
    px, py = (0.25, 0.25) if cid == "guoc_moc" else (0.35, 0.45)
    padx, pady = int((x2 - x1) * px), int((y2 - y1) * py)
    return (max(0, x1 - padx), max(0, y1 - pady), min(W, x2 + padx), min(H, y2 + pady))


def prominence(box, conf, W, H):
    """area_frac × conf; giá trị lớn = nổi bật. Tuple để dòng suối max() phá hoà vị."""
    x1, y1, x2, y2 = box
    area_frac = (x2 - x1) * (y2 - y1) / (W * H)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    d_center = ((cx - W / 2) ** 2 + (cy - H / 2) ** 2) ** 0.5
    return (area_frac * conf, -conf, -d_center)


def pad_final(box, W, H, cid):
    """Nới khung; crop < MIN_SIDE thì nới gấp đôi rồi nới thêm quanh tâm, không bỏ."""
    x1, y1, x2, y2 = pad_box(*box, W=W, H=H, cid=cid)
    if (x2 - x1) < MIN_SIDE or (y2 - y1) < MIN_SIDE:
        px, py = (0.5, 0.5) if cid == "guoc_moc" else (0.7, 0.9)
        bx1, by1, bx2, by2 = box
        padx, pady = int((bx2 - bx1) * px), int((by2 - by1) * py)
        x1, y1 = max(0, bx1 - padx), max(0, by1 - pady)
        x2, y2 = min(W, bx2 + padx), min(H, by2 + pady)
    def grow(lo, hi, size):
        if hi - lo >= MIN_SIDE or size < MIN_SIDE:
            return lo, hi
        c = (lo + hi) / 2
        lo = int(max(0, min(c - MIN_SIDE / 2, size - MIN_SIDE)))
        return lo, min(size, lo + MIN_SIDE)
    x1, x2 = grow(x1, x2, W)
    y1, y2 = grow(y1, y2, H)
    return int(x1), int(y1), int(x2), int(y2)


def belongs(item, host):
    """Vật thuộc host: tâm trong host nới HOST_PAD, hoặc IoA>=IOA_MIN. -> (ok, rule, ioa)"""
    v = ioa(item, host)
    px, py = (host[2] - host[0]) * HOST_PAD, (host[3] - host[1]) * HOST_PAD
    cx, cy = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    if v >= IOA_MIN:
        return True, "ioa", v
    if host[0] - px <= cx <= host[2] + px and host[1] - py <= cy <= host[3] + py:
        return True, "center", v
    return False, None, v


def select_crops(hosts, items_det, count, W, H):
    """Chọn danh sách crop (chưa nới). Không nhận điểm giám khảo.
    hosts/items_det: [{"box","conf"}]. -> (source, branch, K, [{"box","conf","prom","rule","ioa"}])"""
    crowd = count is not None and count >= 4
    K = 1 if count is None else max(1, count)
    ranked = sorted(hosts, key=lambda h: prominence(h["box"], h["conf"], W, H), reverse=True)
    Hset = ranked if crowd else ranked[:K]
    branch = "crowd" if crowd else "few"
    # đường 1: mỗi vật gán cho host có IoA lớn nhất, rồi mỗi host lấy vật conf cao nhất
    per_host = {}
    for it in items_det:
        best = None
        for hi, h in enumerate(Hset):
            ok, rule, v = belongs(it["box"], h["box"])
            if ok and (best is None or v > best[2]):
                best = (hi, rule, v)
        if best:
            per_host.setdefault(best[0], []).append({**it, "rule": best[1], "ioa": round(best[2], 3)})
    if per_host:
        out = []
        for hi in sorted(per_host)[:MAX_CROPS]:     # host nổi bật nhất trước
            b = max(per_host[hi], key=lambda it: it["conf"])
            out.append({**b, "prom": round(prominence(Hset[hi]["box"], Hset[hi]["conf"], W, H)[0], 4)})
        return 1, branch, K, out
    free = [it for it in items_det if it["conf"] >= TAU_ITEM]
    if free:                                         # đường 2
        b = max(free, key=lambda it: it["conf"])
        return 2, branch, K, [{**b, "prom": round(prominence(b["box"], b["conf"], W, H)[0], 4),
                               "rule": None, "ioa": None}]
    if Hset and not crowd:                           # đường 3
        return 3, branch, K, [{**h, "prom": round(prominence(h["box"], h["conf"], W, H)[0], 4),
                               "rule": None, "ioa": None} for h in Hset]
    return 4, branch, K, [{"box": (0, 0, W, H), "conf": None, "prom": None, "rule": None, "ioa": None}]


def ioa(item, host):
    """giao / diện tích item."""
    ix1, iy1 = max(item[0], host[0]), max(item[1], host[1])
    ix2, iy2 = min(item[2], host[2]), min(item[3], host[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a_item = (item[2] - item[0]) * (item[3] - item[1])
    return inter / a_item if a_item else 0.0


# ---------- host từ 3.1 ----------
host_cache = json.load(open(f"{BASE}/output/hanhlt87/host_cache.json", encoding="utf-8"))


def sanitize_host(h):
    """Kiểm định dạng: bỏ host tiếng Việt/not ASCII/quá dài -> person."""
    if not h or not h.isascii() or len(h.split()) > 2:
        return "person"
    return h


def host_of(tag_, image_file):
    """host của ảnh (key cache = tag__image_file_bỏ_đuôi__variant.json)."""
    base = image_file.rsplit(".", 1)[0]
    for var in ("long_english_prompt", "short_english_prompt"):
        k = f"{tag_}__{base}__{var}.json"
        if k in host_cache:
            v = host_cache[k]
            return {"host": sanitize_host(v["host"]), "count": v["count"]}
    return None


# ---------- danh sách ảnh (sheet, image_file, human, concept) ----------
pairs = {}
for f in sorted(glob.glob(f"{BASE}/output/hanhlt87/pairs/*.json")):
    d = json.load(open(f, encoding="utf-8"))
    if os.path.basename(f).split("__")[0] == tag:
        pairs.setdefault(d["image_file"], []).append(d["human_mean"])

_todo = {}
for image_file, hs in sorted(pairs.items()):
    stem = image_file.rsplit(".", 1)[0]
    cid = CONCEPT_OF_STEM.get(stem.split("_")[0])
    if not cid:
        continue
    hc = host_of(tag, image_file)
    host = hc["host"] if hc else "person"
    m = re.search(r"_(\d{2})(?:[_.]|$)", stem)
    nn = m.group(1) if m else "00"
    _todo.setdefault((cid, host), []).append(
        (nn, os.path.join(ROOT, SHEET_DIR[tag], image_file),
         sum(hs) / len(hs), stem,
         hc["count"] if hc else None))

model = YOLOE(f"{MODELS}/yoloe-26l-seg.pt")
model.to(DEVICE)

meta = json.load(open(META, encoding="utf-8")) if os.path.exists(META) else {}

cache_vocab = None
for (cid, host), items in sorted(_todo.items()):
    vocab = [host, DEFINE[cid]]
    if vocab != cache_vocab:
        model.set_classes(vocab, model.get_text_pe(vocab))
        cache_vocab = vocab
    print(f"[{cid} | host={host}] {len(items)} ảnh", flush=True)
    for nn, path, hm, stem, cnt in items:
        key = f"{tag}|{cid}|{nn}"
        if key in meta:
            continue
        r = model.predict(path, conf=CONF_MIN, verbose=False)[0]
        H, W = r.orig_shape
        hosts, items_det = [], []
        for i in range(len(r.boxes)):
            conf_ = float(r.boxes.conf[i])
            x1, y1, x2, y2 = map(int, r.boxes.xyxy[i].tolist())
            if int(r.boxes.cls[i]) == 0:             # lớp 0 = host (tránh nhầm khi tên trùng)
                hosts.append({"box": (x1, y1, x2, y2), "conf": conf_})
            else:
                if r.masks is not None:
                    mask = r.masks.data[i]
                    ys, xs = torch.nonzero(mask, as_tuple=True)
                    if len(xs):
                        if mask.shape[0] != H:
                            sx, sy = W / mask.shape[1], H / mask.shape[0]
                            xs = (xs.float() * sx).long(); ys = (ys.float() * sy).long()
                        x1, x2 = int(xs.min()), int(xs.max())
                        y1, y2 = int(ys.min()), int(ys.max())
                items_det.append({"box": (x1, y1, x2, y2), "conf": conf_})

        source, branch, K, sel = select_crops(hosts, items_det, cnt, W, H)
        img = Image.open(path).convert("RGB")
        cands = []
        for rank, c in enumerate(sel, 1):
            box = (0, 0, W, H) if source == 4 else pad_final(c["box"], W, H, cid)
            fname = f"{tag}_{cid}_{nn}_2tier_r{rank}.jpg"
            img.crop(box).save(os.path.join(OUTDIR, fname), quality=90)
            cands.append({"crop_file": fname, "crop_box": list(box), "rank": rank,
                          "prominence": c["prom"],
                          "conf": None if c["conf"] is None else round(c["conf"], 3),
                          "assign_rule": c["rule"], "ioa": c["ioa"]})
        top = sel[0]
        meta[key] = {"crop_source": source, "branch": branch, "K": K,
                     "n_candidates": len(cands), "candidates": cands,
                     "crop_file": cands[0]["crop_file"], "crop_box": cands[0]["crop_box"],
                     "host": host, "host_count_prompt": cnt, "host_boxes_found": len(hosts),
                     "item_cls": "define" if source in (1, 2) else None,
                     "item_conf": cands[0]["conf"] if source in (1, 2) else None,
                     "human": hm, "stem": stem}
        json.dump(meta, open(META, "w"), ensure_ascii=False, indent=1)
        print(f"  {cid:14s} {nn} src={source} {branch} K={K} crops={len(cands)} "
              f"hosts={len(hosts)} items={len(items_det)}", flush=True)

from collections import Counter
print("[done]", len(meta), "ảnh;",
      "theo đường:", dict(Counter(v["crop_source"] for v in meta.values())))
