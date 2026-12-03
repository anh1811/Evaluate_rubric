#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Helper dùng chung cho các experiment VQAScore có ảnh ref (named_ref /
featured_ref) trên crop ảnh gen. Tách từ /tmp/moqua_def_test.py + /tmp/vqa_gl.py
để tái sử dụng; prompt giữ nguyên như các vòng đã chạy.

Dùng:   from vqa_ref_prompts import CONCEPTS, encode_image, p_yes, score_one
(vqa_crop_ref.py là entry chạy được; file này chỉ là thư viện import)."""
import base64
import io
import json
import math
import os
import sys
import unicodedata

BASE = "/workspace/genai/anhnn99/evaluation_image"
sys.path.insert(0, BASE)
os.chdir(BASE)

from dsg_pipeline import MODEL, map_concurrent  # noqa: E402

N_AVG = 3

# 2026-11-16: ref chuyển sang references/ — mỗi concept một folder (tên = name_vi,
# bỏ phần ngoặc), file ref chính trùng tên folder; folder còn chứa ảnh gen phụ
# (tenfolder_cid_NN.jpg). Trước đây dùng hanhlt87-evaluation/ref/ phẳng.
REFDIR = os.path.join(BASE, "references")
_rub = json.load(open("rubric_trang_phuc.json", encoding="utf-8"))
_dirs = {unicodedata.normalize("NFC", d).strip().lower(): d
         for d in os.listdir(REFDIR) if os.path.isdir(os.path.join(REFDIR, d))}
CONCEPTS = {}
for c in _rub["concepts"]:
    base = unicodedata.normalize("NFC", c["name_vi"]).split("(")[0].strip().lower()
    _d = _dirs[base]
    _main = next(f for f in os.listdir(os.path.join(REFDIR, _d))
                 if unicodedata.normalize("NFC", f).rsplit(".", 1)[0].strip().lower() == base)
    CONCEPTS[c["id"]] = {"ref": os.path.join(REFDIR, _d, _main),
                         "name_vi": c["name_vi"], "gloss": c["gloss_en"]}

# 2026-12-02: MỌI định nghĩa feature chỉ lấy từ rubric_trang_phuc.json (gloss_en).
# Bỏ hoàn toàn các bản hardcode ngoài rubric (non_quai_thao/khan_mo_qua cũ) —
# sửa rubric rồi re-run là ăn theo, không còn nguồn sự thật thứ hai.
FEATURES = {cid: c["gloss"] for cid, c in CONCEPTS.items()}
ARTICLE = {c: "garment's" for c in CONCEPTS}
for c in ["non_quai_thao", "non_la"]:
    ARTICLE[c] = "hat's"
for c in ["khan_mo_qua", "khan_ran", "khan_van", "khan_xep"]:
    ARTICLE[c] = "headwear's"
ARTICLE["guoc_moc"] = "footwear's"

BLOCKS_NAMED = [
    ('Image 1 is the reference photo of "{name}" ({gloss}).', "ref"),
    ("Image 2 is the image to evaluate:", "gen"),
    ("Ignore the style, colors and background of the reference photo; "
     'compare only the {article} defining features.\n'
     'Does Image 2 show a "{name}"? Answer Yes or No only.', None),
]
BLOCKS_FEATURED = [
    ('Image 1 is the reference photo of "{name}" ({gloss}).\n'
     "Its defining features: {features}.", "ref"),
    ("Image 2 is the image to evaluate:", "gen"),
    ("Ignore the features of other subjects, style, colors and background of the reference photo; "
     'compare only the {name}\'s defining features. \n'
     'Does Image 2 show a "{name}"? Answer Yes or No only.', None),
]


def encode_image(p):
    from PIL import Image
    img = Image.open(p)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def p_yes(payload):
    import requests
    r = requests.post(
        f"{os.environ.get('BASE_URL', 'http://qwen3-8-flash-next-v1.cyberspace.vn/v1')}/chat/completions",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ.get('API_KEY', 'EMPTY')}"},
        json=payload, timeout=int(os.environ.get("TIMEOUT", "180")),
    )
    if r.status_code == 400:
        payload.pop("chat_template_kwargs", None)
        r = requests.post(
            f"{os.environ.get('BASE_URL', 'http://qwen3-8-flash-next-v1.cyberspace.vn/v1')}/chat/completions",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.environ.get('API_KEY', 'EMPTY')}"},
            json=payload, timeout=int(os.environ.get("TIMEOUT", "180")))
    if r.status_code == 400:
        payload.pop("seed", None)
        r = requests.post(
            f"{os.environ.get('BASE_URL', 'http://qwen3-8-flash-next-v1.cyberspace.vn/v1')}/chat/completions",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.environ.get('API_KEY', 'EMPTY')}"},
            json=payload, timeout=int(os.environ.get("TIMEOUT", "180")))
    r.raise_for_status()
    lp = (r.json()["choices"][0].get("logprobs") or {}).get("content") or []
    if not lp:
        raise ValueError("no logprobs.content")
    t_lp = o_lp = None
    for cand in lp[0].get("top_logprobs") or []:
        t = cand["token"].strip().lower()
        if t == "yes" and t_lp is None:
            t_lp = cand["logprob"]
        elif t == "no" and o_lp is None:
            o_lp = cand["logprob"]
    if t_lp is not None:
        return math.exp(t_lp)
    if o_lp is not None:
        return 1 - math.exp(o_lp)
    return 0.0


def compose(blocks, cid, b64r, b64g):
    parts, kws = [], {}
    c = CONCEPTS[cid]
    for text, tag in blocks:
        parts.append({"type": "text", "text": text.format(
            name=c["name_vi"], gloss=c["gloss"], features=FEATURES[cid],
            article=ARTICLE[cid])})
        if tag:
            kws[tag] = len(parts)
    for tag, b64 in sorted([("ref", b64r), ("gen", b64g)], key=lambda x: -kws[x[0]]):
        parts.insert(kws[tag], {"type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


def mk_payload_multi(content):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1, "temperature": 0, "seed": 42,
        "logprobs": True, "top_logprobs": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def score_one(job):
    """job = {cid, path}; trả về {'named_ref': p, 'featured_ref': p} (N_AVG lần lấy trung bình)."""
    b64r = encode_image(CONCEPTS[job["cid"]]["ref"])
    b64g = encode_image(job["path"])
    out = {}
    for key, blocks in [("named_ref", BLOCKS_NAMED), ("featured_ref", BLOCKS_FEATURED)]:
        pa = mk_payload_multi(compose(blocks, job["cid"], b64r, b64g))
        out[key] = sum(map_concurrent(lambda _: p_yes(dict(pa)), range(N_AVG))) / N_AVG
    return out
