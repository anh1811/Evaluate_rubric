#!/usr/bin/env python
"""Quét thư mục ảnh tham chiếu -> data/manifest_gallery.csv.

Bố cục: <reference_dir>/<keyword>/*.jpg — mỗi thư mục con cấp 1 là một lớp (keyword).
subject_id = slugify(keyword): "Áo dài nam" hoặc "ao_dai_nam" đều thành ao_dai_nam.
Ảnh trong thư mục con sâu hơn vẫn thuộc keyword cấp 1. Ảnh nằm thẳng ở gốc bị bỏ qua (liệt kê).
Keyword không có trong rubric/confusables.yaml vẫn được ghi (là một lớp hợp lệ, ví dụ lớp
dễ nhầm ngoài nhóm), nhưng được cảnh báo: nó không có nhóm dễ nhầm riêng nên E1 không chấm ảnh
của lớp đó làm truy vấn, chỉ dùng làm ứng viên cho lớp khác.

    python scripts/make_gallery_manifest.py --config config.yaml \
        [--ref-dir <reference folder>] [--source ref_set] [--label-checked] [--append]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embgate.config import load_config, load_subjects  # noqa: E402
from embgate.dataio import slugify  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scan(root: Path):
    """-> (rows [(path, keyword_folder, subject_id)], ảnh ở gốc)."""
    rows, loose = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        rel = p.relative_to(root)
        if len(rel.parts) < 2:
            loose.append(str(p))
            continue
        rows.append((str(p.resolve()), rel.parts[0], slugify(rel.parts[0])))
    return rows, loose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ref-dir", default=None, help="mặc định paths.reference_dir trong config")
    ap.add_argument("--source", default="ref_set")
    ap.add_argument("--label-checked", action="store_true", help="nhãn đã được người kiểm")
    ap.add_argument("--append", action="store_true", help="thêm vào manifest có sẵn")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(a.ref_dir) if a.ref_dir else cfg.path("reference_dir")
    if root is None or not root.is_dir():
        sys.exit(f"không thấy thư mục ảnh tham chiếu: {root} (truyền --ref-dir hoặc sửa "
                 "paths.reference_dir trong config.yaml)")
    subjects = load_subjects(cfg)
    known = set(subjects.confusables) | {c for v in subjects.confusables.values() for c in v}

    rows, loose = scan(root)
    if not rows:
        sys.exit(f"{root} không có thư mục con keyword nào chứa ảnh")
    # hai thư mục khác tên nhưng cùng slug -> gộp, báo ra
    folders = {}
    for _, kw, sid in rows:
        folders.setdefault(sid, set()).add(kw)
    for sid, kws in folders.items():
        if len(kws) > 1:
            print(f"!! các thư mục {sorted(kws)} cùng thành subject_id={sid} -> gộp chung một lớp")

    df = pd.DataFrame([{"image_path": p, "subject_id": sid, "keyword": kw, "source": a.source,
                        "label_checked": a.label_checked, "bbox": ""} for p, kw, sid in rows])
    out = cfg.path("gallery_manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.append and out.exists():
        df = pd.concat([pd.read_csv(out), df]).drop_duplicates("image_path", keep="first")
    df.to_csv(out, index=False)

    cnt = df.subject_id.value_counts().sort_index()
    print(f"[ok] {len(df)} ảnh, {len(cnt)} lớp -> {out}")
    for sid, n in cnt.items():
        flag = []
        if sid not in subjects.confusables:
            flag.append("không có nhóm dễ nhầm" if sid in known else "KHÔNG có trong rubric/confusables.yaml")
        if n < cfg.min_per_class:
            flag.append(f"< {cfg.min_per_class} ảnh")
        print(f"  {sid:24s} {n:4d}  {'; '.join(flag)}")
    missing = sorted(set(subjects.confusables) - set(cnt.index))
    if missing:
        print(f"\n!! chủ thể trong rubric chưa có thư mục ảnh: {missing}")
    if loose:
        print(f"\n!! {len(loose)} ảnh nằm thẳng ở gốc (không thuộc keyword nào), bỏ qua: {loose[:10]}")


if __name__ == "__main__":
    main()
