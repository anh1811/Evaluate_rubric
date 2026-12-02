#!/usr/bin/env python
"""Crop + embed kho tham chiếu cho mọi encoder × crop, rồi chạy E0 (kiểm kho) và kiểm rò rỉ.

E0 (chỉ báo cáo, không có điểm dừng):
  - số ảnh mỗi lớp, lớp có < min_per_class ảnh;
  - cặp ảnh trùng gần (sim > near_dup_sim), đánh dấu riêng cặp KHÁC lớp (dấu hiệu nhãn sai);
  - tỉ lệ crop fallback.
Rò rỉ (nếu đã có manifest_eval.csv): trùng hash + trùng embedding > leak_sim -> exit 1.

    python scripts/build_gallery.py --config config.yaml [--encoders siglip2,dinov2] [--crop off,on]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embgate.config import load_config  # noqa: E402
from embgate.dataio import (dump_json, load_eval, load_gallery, parse_crop, parse_list,  # noqa: E402
                            run_dir, run_meta)
from embgate.embed import Models, content_hashes, embed_rows  # noqa: E402
from embgate.leakage import check_leakage, within_near_duplicates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--encoders", default=None)
    ap.add_argument("--crop", default=None, help="off,on")
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    encs, crops = parse_list(a.encoders, cfg.encoders), parse_crop(a.crop)
    gal = load_gallery(cfg)
    ev = load_eval(cfg) if cfg.path("eval_manifest").exists() else None
    out = run_dir(cfg, a.run_id, "e0")
    models = Models(cfg)

    counts = gal.subject_id.value_counts().sort_index()
    report = {"n_images": len(gal), "n_classes": int(len(counts)),
              "per_class": counts.to_dict(),
              "below_min_per_class": {k: int(v) for k, v in counts.items() if v < cfg.min_per_class},
              "singletons": [k for k, v in counts.items() if v == 1],
              "by_source": gal.source.value_counts().to_dict(),
              "label_checked": int(gal.label_checked.sum()),
              "configs": {}}
    g_hash = content_hashes(gal.image_path)
    dup_hash = gal.assign(h=g_hash)[pd.Series(g_hash).duplicated(keep=False).to_numpy()]
    report["exact_dup_files"] = dup_hash.groupby("h").image_path.apply(list).tolist()
    leak_fail = False
    if ev is not None:
        e_hash = content_hashes(ev.image_path)

    md = [f"# E0 — Kiểm kho tham chiếu\n", f"- {len(gal)} ảnh, {len(counts)} lớp; "
          f"{len(report['below_min_per_class'])} lớp < {cfg.min_per_class} ảnh; "
          f"{len(report['singletons'])} lớp chỉ có 1 ảnh (không chạy LOO được).",
          f"- Nguồn: {report['by_source']}; đã kiểm nhãn: {report['label_checked']}/{len(gal)}",
          f"- File trùng y hệt (hash): {len(report['exact_dup_files'])} nhóm\n",
          "| lớp | số ảnh |", "|---|---|"] + [f"| {k} | {v} |" for k, v in counts.items()]

    for enc in encs:
        for crop_on in crops:
            tag = f"{enc}/crop={'on' if crop_on else 'off'}"
            X, infos = embed_rows(gal.image_path.tolist(), gal.subject_id.tolist(), cfg, enc,
                                  crop_on, models, gal.bbox.tolist())
            dups = within_near_duplicates(X, cfg.near_dup_sim)
            lab = gal.subject_id.to_numpy()
            dd = [{"a": gal.image_path[i], "b": gal.image_path[j], "sim": s,
                   "label_a": lab[i], "label_b": lab[j], "cross_class": lab[i] != lab[j]}
                  for i, j, s in dups]
            fb = np.mean([inf.get("crop_status") == "fallback" for inf in infos]) if crop_on else None
            c = {"near_dups": dd, "n_near_dups": len(dd),
                 "n_cross_class_dups": sum(d["cross_class"] for d in dd),
                 "crop_fallback_rate": fb}
            if ev is not None:
                Xe, _ = embed_rows(ev.image_path.tolist(), ev.target_subject_id.tolist(), cfg, enc,
                                   crop_on, models)
                lk = check_leakage(g_hash, e_hash, X, Xe, cfg.leak_sim)
                c["leakage"] = {"hash_dups": [(gal.image_path[i], ev.image_path[j]) for i, j in lk["hash_dups"]],
                                "near_dups": [(gal.image_path[i], ev.image_path[j], s) for i, j, s in lk["near_dups"]]}
                leak_fail |= not lk["ok"]
            report["configs"][tag] = c
            md.append(f"\n## {tag}\n- trùng gần (>{cfg.near_dup_sim}): {len(dd)} cặp, "
                      f"**{c['n_cross_class_dups']} cặp khác lớp**"
                      + (f"; crop fallback {100 * fb:.1f}%" if fb is not None else ""))
            for d in dd:
                if d["cross_class"]:
                    md.append(f"  - {d['label_a']} ↔ {d['label_b']} ({d['sim']:.3f}): `{d['a']}` / `{d['b']}`")
            if ev is not None:
                lk = c["leakage"]
                md.append(f"- rò rỉ với tập đánh giá: {len(lk['hash_dups'])} trùng hash, "
                          f"{len(lk['near_dups'])} trùng embedding > {cfg.leak_sim}")

    dump_json({"meta": run_meta(cfg, {"encoders": encs, "crop": crops}), "e0": report},
              out / "metrics.json")
    (out / "report_e0.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[done] -> {out}")
    if leak_fail:
        sys.exit("!! RÒ RỈ: có ảnh tập đánh giá trùng với kho. Loại khỏi kho rồi chạy lại.")


if __name__ == "__main__":
    main()
