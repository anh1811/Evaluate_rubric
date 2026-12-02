#!/usr/bin/env python
"""Crop + embed tập đánh giá (manifest_eval.csv) vào cache cho mọi encoder × crop.
Crop dùng truy vấn của chủ thể MỤC TIÊU (target_subject_id).

    python scripts/embed_eval.py --config config.yaml [--encoders ...] [--crop off,on]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embgate.config import load_config  # noqa: E402
from embgate.dataio import load_eval, parse_crop, parse_list  # noqa: E402
from embgate.embed import Models, embed_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--encoders", default=None)
    ap.add_argument("--crop", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ev = load_eval(cfg)
    models = Models(cfg)
    for enc in parse_list(a.encoders, cfg.encoders):
        for crop_on in parse_crop(a.crop):
            X, infos = embed_rows(ev.image_path.tolist(), ev.target_subject_id.tolist(), cfg, enc,
                                  crop_on, models)
            fb = np.mean([i.get("crop_status") == "fallback" for i in infos])
            print(f"{enc}/crop={'on' if crop_on else 'off'}: {X.shape}, crop fallback {100 * fb:.1f}%")


if __name__ == "__main__":
    main()
