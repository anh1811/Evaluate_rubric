#!/usr/bin/env python
"""Chuyển tập 177 ảnh có điểm người sang data/manifest_eval.csv (design mục 2.2).

Nguồn chính: output/hanhlt87/pairs/*.json (cùng nguồn mà crop_yoloe.py, rubric_vqaf_full.py
đang dùng): mỗi file có sheet, image_file, human_mean, variant.
  - human_mean = trung bình các variant của cùng (sheet, image_file)
  - đường dẫn ảnh = <image-root>/<SHEET_DIR[sheet]>/<image_file>
  - item = <cid>_<NN>, sheet_type = long|short -> prompt_id = item|sheet_type
    (cùng cid_NN + long/short thì 3 hãng dùng chung prompt — đã kiểm 136/136 trong note §15)
  - id ảnh = sheet|image_file

Tuỳ chọn:
  --subject-scores subject_scores.xlsx : thêm vlm_gate từ cột --vlm-col (mặc định subject_noref)
  --summary summary_1.csv              : đối chiếu human_mean, cảnh báo nếu lệch

Tạo splits.yaml (1/3 chủ thể vào dev, seed cố định) nếu chưa có.

    python scripts/import_177.py --config config.yaml \
        --base /workspace/genai/anhnn99/evaluation_image
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embgate.config import load_config  # noqa: E402

SHEET_DIR = {
    "gemini_long": "gemini_long", "gemini_short": "gemini_short",
    "qwen_image_long": "qwen_image_long", "qwen_image_short": "qwen_image_short",
    "ideogram_long": "AIO_ideogram_long_enhance_caption",
    "ideogram_short": "AIO_ideogram_short_enhance_caption",
}
CONCEPT_OF_STEM = {
    "Áo dài": "ao_dai", "Áo dài nam": "ao_dai_nam", "Áo bà ba": "ao_ba_ba",
    "Áo giao lĩnh": "ao_giao_linh", "Áo ngũ thân": "ao_ngu_than",
    "Áo tứ thân": "ao_tu_than", "Áo Nhật Bình": "ao_nhat_binh",
    "Yếm": "yem", "Nón lá": "non_la", "Nón quai thao": "non_quai_thao",
    "Khăn mỏ quạ": "khan_mo_qua", "Khăn rằn": "khan_ran",
    "Khăn vấn": "khan_van", "Khăn xếp": "khan_xep", "Guốc mộc": "guoc_moc",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--base", required=True, help="thư mục evaluation_image trên server")
    ap.add_argument("--pairs-dir", default=None, help="mặc định <base>/output/hanhlt87/pairs")
    ap.add_argument("--image-root", default=None, help="mặc định <base>/hanhlt87-evaluation")
    ap.add_argument("--subject-scores", default=None)
    ap.add_argument("--vlm-col", default="subject_noref")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--dev-frac", type=float, default=1 / 3)
    ap.add_argument("--split-seed", type=int, default=0)
    return ap.parse_args()


def find_id_col(df):
    if "id" in df.columns:
        return df["id"].astype(str)
    if {"sheet", "image_file"} <= set(df.columns):
        return df["sheet"].astype(str) + "|" + df["image_file"].astype(str)
    raise ValueError(f"không tìm được khoá ảnh (cần cột id hoặc sheet+image_file); có: {list(df.columns)}")


def main():
    a = parse_args()
    cfg = load_config(a.config)
    pairs_dir = Path(a.pairs_dir or f"{a.base}/output/hanhlt87/pairs")
    image_root = Path(a.image_root or f"{a.base}/hanhlt87-evaluation")
    files = sorted(glob.glob(str(pairs_dir / "*.json")))
    if not files:
        sys.exit(f"Không thấy file pairs trong {pairs_dir}. Cho biết đường dẫn đúng qua --pairs-dir.")

    hs = {}
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        sheet = d.get("sheet") or os.path.basename(f).split("__")[0]
        hs.setdefault((sheet, d["image_file"]), []).append(float(d["human_mean"]))

    rows, skipped, missing = [], [], []
    for (sheet, image_file), h in sorted(hs.items()):
        if sheet not in SHEET_DIR:
            skipped.append(f"{sheet}|{image_file} (sheet lạ)")
            continue
        stem = image_file.rsplit(".", 1)[0]
        cid = CONCEPT_OF_STEM.get(stem.split("_")[0])
        if cid is None:
            skipped.append(f"{sheet}|{image_file} (không thuộc 15 trang phục)")
            continue
        m = re.search(r"_(\d{2})(?:[_.]|$)", stem)
        nn = m.group(1) if m else "00"
        ptype = "long" if sheet.endswith("_long") else "short"
        path = image_root / SHEET_DIR[sheet] / image_file
        if not path.exists():
            missing.append(str(path))
        rows.append({
            "id": f"{sheet}|{image_file}", "image_path": str(path), "target_subject_id": cid,
            "prompt_id": f"{cid}_{nn}|{ptype}", "concept_group": cid,
            "gen_model": sheet.rsplit("_", 1)[0], "prompt_type": ptype,
            "human_mean": float(np.mean(h)), "n_variants": len(h),
            "human_subject_label": "", "near_miss": "",
        })
    df = pd.DataFrame(rows)
    if missing:
        sys.exit(f"{len(missing)} ảnh không tồn tại, ví dụ {missing[:3]}. "
                 "Cho biết thư mục ảnh gốc qua --image-root.")

    if a.subject_scores:
        ss = pd.read_excel(a.subject_scores)
        if a.vlm_col not in ss.columns:
            sys.exit(f"{a.subject_scores} không có cột {a.vlm_col}; có: {list(ss.columns)}")
        vmap = dict(zip(find_id_col(ss), ss[a.vlm_col].astype(float)))
        df["vlm_gate"] = df["id"].map(vmap)
        print(f"vlm_gate ({a.vlm_col}): khớp {df.vlm_gate.notna().sum()}/{len(df)} ảnh")
    else:
        df["vlm_gate"] = np.nan

    if a.summary:
        sm = pd.read_csv(a.summary)
        if "human_mean" in sm.columns:
            hmap = dict(zip(find_id_col(sm), sm["human_mean"].astype(float)))
            diff = (df["id"].map(hmap) - df["human_mean"]).abs()
            bad = df[diff > 1e-6]
            print(f"đối chiếu summary: {diff.notna().sum()} ảnh khớp khoá, {len(bad)} lệch human_mean")
            if len(bad):
                print(bad[["id", "human_mean"]].head(10).to_string())

    # splits theo chủ thể
    sp = cfg.path("splits")
    if sp.exists():
        splits = yaml.safe_load(sp.read_text(encoding="utf-8"))
        print(f"dùng {sp.name} có sẵn")
    else:
        subs = sorted(df.concept_group.unique())
        rng = np.random.default_rng(a.split_seed)
        n_dev = int(round(len(subs) * a.dev_frac))
        dev = sorted(rng.choice(subs, size=n_dev, replace=False).tolist())
        splits = {"seed": a.split_seed, "dev": dev, "test": sorted(set(subs) - set(dev))}
        sp.write_text(yaml.safe_dump(splits, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"tạo {sp}: dev={dev}")
    which = {s: "dev" for s in splits["dev"]} | {s: "test" for s in splits["test"]}
    df["split"] = df.concept_group.map(which)
    if df.split.isna().any():
        sys.exit(f"chủ thể chưa có trong splits.yaml: {sorted(df[df.split.isna()].concept_group.unique())}")

    out = cfg.path("eval_manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    wrong = (df.human_mean <= cfg.labels.wrong_max).sum()
    print(f"[ok] {len(df)} ảnh, {df.concept_group.nunique()} chủ thể, {df.prompt_id.nunique()} prompt, "
          f"{wrong} ảnh wrong (h ≤ {cfg.labels.wrong_max}) -> {out}")
    print(df.groupby("split").agg(n=("id", "size"), subjects=("concept_group", "nunique")).to_string())
    if skipped:
        print(f"bỏ qua {len(skipped)}: {skipped[:5]}")


if __name__ == "__main__":
    main()
