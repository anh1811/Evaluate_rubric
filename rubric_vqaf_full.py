# -*- coding: utf-8 -*-
"""Chạy TOÀN BỘ pipeline rubric_judge trên 177 ảnh nhưng THAY cổng gate_mc
bằng điểm vqaF (featured_ref, crop tốt nhất theo vqaF — đã có sẵn điểm).

p_gate := vqaF (không tốn call) → các bước còn lại giữ nguyên rubric_judge:
  features (3a) → extract_prompt_checks (3b/4, bỏ prompt) → any_wrong 3b/4 →
  technical (5) → ghép expected/hard theo công thức Judge.score.

Tối ưu concurrence:
  - Phase A: extract_prompt_checks dedupe theo nội dung prompt (chạy trước, cache đĩa).
  - Mỗi ảnh: encode base64 MỘT lần dù có ~25-30 câu hỏi (yes_no gốc re-encode mỗi call).
  - 2 cấp pool: 8 ảnh song song × 6 câu hỏi/ảnh (peak 48 call, chỉnh qua env).
  - Resume theo id; lock + flush định kỳ.

Chạy:  OUTER_CONCURRENCY=8 INNER_CONCURRENCY=6 python rubric_vqaf_full.py
Kết quả: output/hanhlt87/rubric_vqaf_full.json
"""
from __future__ import annotations

import glob
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from rubric_judge import Judge, YN_LETTERS

try:                       # nén ảnh full >12MB trước base64 (vLLM cap 16MB data-URL)
    from run_rubric_gate_all177 import ask_path
except ImportError:
    def ask_path(p): return p

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output", "hanhlt87", "rubric_vqaf_full.json")
QG_CACHE = os.path.join(BASE, "output", "hanhlt87", "rubric_vqaf_full_promptcache.json")

OUTER = int(os.getenv("OUTER_CONCURRENCY", "8"))
INNER = int(os.getenv("INNER_CONCURRENCY", "6"))

LOCKS_CKPT = threading.Lock()


def variant_of(sheet: str) -> str:
    # 2026-11-16: sinh câu 3b/4 từ prompt TIẾNG ANH (question sinh từ Việt gây lệch
    # dịch thuật — tên trang phục bị paraphrase khi dịch sang câu hỏi tiếng Anh).
    return "long_english_prompt" if sheet.endswith("_long") else "short_english_prompt"


def load_jobs() -> list[dict]:
    """177 ảnh: crop tốt nhất theo vqaF + human + prompt_vi tương ứng sheet."""
    best = json.load(open(os.path.join(BASE, "output/hanhlt87/best_crop_by_vqaF.json")))
    humans = json.load(open(os.path.join(BASE, "output/hanhlt87/blind2step_scores_177.json")))["humans"]
    # cid/NN parse từ image_file bên trong pair (đủ cho mọi dạng đuôi của 6 sheet):
    # "Guốc mộc_guoc_moc_01.ideogram_00001_", "Áo dài nam_ao_dai_nam_02.gemini_long", ...
    import re
    all_pairs = {}
    for fp in glob.glob(os.path.join(BASE, "output/hanhlt87/pairs", "*.json")):
        d = json.load(open(fp, encoding="utf-8"))
        if d["variant"] != variant_of(d["sheet"]):
            continue
        stem = d["image_file"].rsplit(".", 1)[0]
        m = re.match(r"^.*?_(.+?)_(\d{2})(?:[._].*)?$", stem)
        if m:
            all_pairs[f'{d["sheet"]}/{m.group(1)}_{m.group(2)}'] = d["prompt"]
    jobs = []
    orig = {r["id"]: r["orig"] for r in json.load(open(
        os.path.join(BASE, "output/hanhlt87/viewer_data.json")))}
    for rid, rec in sorted(best.items()):
        prompt = all_pairs.get(rid)
        if prompt is None:
            print("!! không tìm thấy prompt:", rid)
            continue
        sheet, stem = rid.split("/")
        cid, nn = stem.rsplit("_", 1)
        jobs.append({"id": rid, "sheet": sheet, "cid": cid,
                     "path": rec["path"], "full": orig[rid],
                     "p_gate": rec["vqaF"],
                     "human": float(humans[rid]), "prompt": prompt})
    return jobs


def phase_a_checks(judge: Judge, jobs: list[dict]) -> dict:
    """extract_prompt_checks cho từng prompt duy nhất (cid, prompt); cache đĩa."""
    uniq = {}
    for j in jobs:
        uniq.setdefault(j["cid"] + "\x00" + j["prompt"], (j["cid"], j["prompt"]))
    cache = json.load(open(QG_CACHE)) if os.path.exists(QG_CACHE) else {}
    todo = {k: v for k, v in uniq.items() if k not in cache}
    print(f"phase A: {len(uniq)} prompt duy nhất, còn {len(todo)} cần gọi")
    if todo:
        with ThreadPoolExecutor(max_workers=OUTER) as ex:
            futs = {ex.submit(judge.extract_prompt_checks, p, cid): k
                    for k, (cid, p) in todo.items()}
            for i, f in enumerate(futs, 1):
                cache[futs[f]] = f.result()
                if i % 10 == 0 or i == len(futs):
                    json.dump(cache, open(QG_CACHE, "w"), ensure_ascii=False)
    json.dump(cache, open(QG_CACHE, "w"), ensure_ascii=False)
    return cache


def yn_text(question: str, allow_not_visible: bool) -> str:
    opts = "A. Yes\nB. No" + ("\nC. Not visible in the image" if allow_not_visible else "")
    return (f"Look carefully at the image.\nQuestion: {question}\n{opts}\n"
            "Answer with one letter only.")


def run_image(judge: Judge, job: dict, checks: dict, img_part: dict, full_part: dict) -> dict:
    """Gom MỌI câu yes/no của ảnh, gọi song song inner pool, ghép điểm như Judge.score.

    Ảnh theo loại câu (luật 2026-11-27, cập nhật: 3b hỏi ảnh full): features 3a
    (đặc điểm rubric của đối tượng) → ảnh CROP; còn lại — subject_attributes 3b,
    secondary 4, technical 5 — → ảnh FULL (câu 3b sinh từ prompt mô tả cả bức tranh,
    gồm số người/pose/vật cầm tay nên phải nhìn ảnh đủ)."""
    c = judge.concepts[job["cid"]]
    # 3a features (đúng filter(features): bỏ context nếu tắt; not_visible = tính đúng)
    feat_qs = [(f["q"], True) for f in c["features"]
               if not (f["kind"] == "context" and not judge.use_context_features)]
    s3b_qs = [(q, True) for q in checks.get("subject_attributes", [])]
    s4_qs = [(q, True) for q in checks.get("secondary", [])]
    tech_qs = [(q, False) for q in judge.rubric["technical_checks"]]

    qs = feat_qs + s3b_qs + s4_qs + tech_qs
    n_f, n_3, n_4 = len(feat_qs), len(s3b_qs), len(s4_qs)
    # ảnh theo nhóm: [0..n_f) = crop (rubric features), [n_f..) = full (3b + 4 + 5)
    n_obj = n_f

    def ask(item):
        g, (q, nv) = item                     # index toàn cục — không lệch nhóm
        letters = ["A", "B", "C"] if nv else ["A", "B"]
        part = img_part if g < n_obj else full_part
        p = judge._letter_probs([part, {"type": "text", "text": yn_text(q, nv)}], letters)
        return g, {YN_LETTERS[L]: p.get(L, 0.0) for L in letters}

    res = {"feat": {}, "3b": {}, "4": {}, "5": {}}
    with ThreadPoolExecutor(max_workers=min(INNER, len(qs))) as ex:
        for g, d in ex.map(ask, enumerate(qs)):
            res[("feat" if g < n_f else "3b" if g < n_f + n_3 else "4" if g < n_f + n_3 + n_4 else "5")][g] = d

    def grp_get(grp, lo, hi):
        return [res[grp][g] for g in range(lo, hi)]

    # ---- công thức ghép giống hệt rubric_judge.Judge.score (p_gate = vqaF) ----
    feats = [d["yes"] + d.get("not_visible", 0.0) for d in grp_get("feat", 0, n_f)]
    p3b = [1.0 - (d["yes"] + d.get("not_visible", 0.0)) for d in grp_get("3b", n_f, n_f + n_3)]
    p4 = [1.0 - (d["yes"] + d.get("not_visible", 0.0)) for d in grp_get("4", n_f + n_3, n_f + n_3 + n_4)]
    p5 = [d["yes"] for d in grp_get("5", n_f + n_3 + n_4, len(qs))]
    d3b = max(p3b, default=0.0)
    d4 = max(p4, default=0.0)
    d5 = max(p5, default=0.0)
    p_gate = job["p_gate"]

    base_exp = max(2.0, 5.0 - sum(1.0 - p for p in feats))
    passed_exp = max(2.0, base_exp - d3b - d4 - d5)
    # rớt cổng (= 1 theo luật hard) → expected chốt 1.0, không trộn mềm nữa
    expected = 1.0 if p_gate < 0.5 else p_gate * passed_exp + (1.0 - p_gate) * 1.0

    if p_gate < 0.5:
        hard = 1
    else:
        base = max(2, 5 - sum(p < 0.5 for p in feats))
        hard = max(2, base - int(d3b >= 0.5) - int(d4 >= 0.5) - int(d5 >= 0.5))

    # p_gate liên tục thay cho expected (điểm dòng reward có cổng vqaF thay MCQ)
    return {"id": job["id"], "sheet": job["sheet"], "concept": job["cid"],
            "human": job["human"], "p_gate_vqaf": p_gate,
            "p_features": feats, "d3b": d3b, "d4": d4, "d5": d5,
            "p3b": p3b, "p4": p4, "p5": p5,
            "expected": expected, "hard": hard}


def main():
    judge = Judge("http://qwen3-8-flash-next-v1.cyberspace.vn/v1",
                  "Qwen/Qwen3.8-Flash-Next")
    jobs = load_jobs()
    print("jobs:", len(jobs))
    cache = phase_a_checks(judge, jobs)

    done = {}
    if os.path.exists(OUT):
        for r in json.load(open(OUT)):
            done[r["id"]] = r
        print("resume, đã có", len(done))
    todo = [j for j in jobs if j["id"] not in done]

    rows = []
    ckpt_lock = threading.Lock()
    n_calls = 0

    def work(j):
        nonlocal n_calls
        checks = cache[j["cid"] + "\x00" + j["prompt"]]
        img_part = judge._image_part(j["path"])     # crop (đối tượng) — encode 1 lần
        full_part = judge._image_part(ask_path(j["full"]))  # ảnh full (bối cảnh/kỹ thuật)
        r = run_image(judge, j, checks, img_part, full_part)
        with ckpt_lock:
            rows.append(r)
            n_calls += 1
        return r

    with ThreadPoolExecutor(max_workers=OUTER) as ex:
        for i, _ in enumerate(ex.map(work, todo), 1):
            if i % 5 == 0 or i == len(todo):
                with LOCKS_CKPT:
                    json.dump(sorted(rows + list(done.values()), key=lambda x: x["id"]),
                              open(OUT, "w"), ensure_ascii=False, indent=1)
                print(f"[{i}/{len(todo)}] checkpoint", flush=True)
    json.dump(sorted(rows + list(done.values()), key=lambda x: x["id"]),
              open(OUT, "w"), ensure_ascii=False, indent=1)
    print("saved:", OUT, "— tổng ảnh:", len(rows) + len(done))


if __name__ == "__main__":
    main()
