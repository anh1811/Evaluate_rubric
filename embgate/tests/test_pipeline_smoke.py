"""Chạy thử build_gallery (E0) + run_loo (E1, E5) với encoder giả và ảnh tổng hợp.
Dữ liệu giả chỉ nằm trong tmp_path của test."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

import embgate.encoders as enc_mod
from embgate.encoders import l2norm

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"ao_dai": (200, 40, 40), "ao_dai_nam": (40, 40, 200), "ao_ngu_than": (40, 190, 40)}


class FakeEncoder:
    def __init__(self, name, *a, **k):
        self.name = name

    def encode(self, images):
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((16, 16)), float) / 255
            h = [np.histogram(a[..., c], bins=6, range=(0, 1))[0] for c in range(3)]
            out.append(np.concatenate([a.mean((0, 1)) * 4, np.concatenate(h) / 256]))
        return l2norm(np.array(out))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setitem(enc_mod.REGISTRY, "fake", FakeEncoder)
    rng = np.random.default_rng(0)
    rows = []
    for c, col in COLORS.items():
        for k in range(4):
            arr = np.clip(np.array(col) + rng.normal(0, 25, (24, 24, 3)), 0, 255).astype("uint8")
            p = tmp_path / "img" / f"{c}_{k}.png"
            p.parent.mkdir(exist_ok=True)
            Image.fromarray(arr).save(p)
            rows.append({"image_path": str(p), "subject_id": c, "source": "ref_set",
                         "label_checked": True, "bbox": ""})
    (tmp_path / "data").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "data/manifest_gallery.csv", index=False)
    rubric = {"concepts": [
        {"id": "ao_dai", "confusables": ["ao_dai_nam", "ao_ngu_than"]},
        {"id": "ao_dai_nam", "confusables": ["ao_ngu_than", "ao_dai"],
         "accept_as_correct": ["ao_ngu_than"]},
        {"id": "ao_ngu_than", "confusables": ["ao_dai_nam", "ao_dai"]}]}
    (tmp_path / "rubric.json").write_text(json.dumps(rubric))
    cfg = {"paths": {"rubric": "rubric.json", "confusables": None},
           "encoders": ["fake"], "crop": {"detector": "none"},
           "scorer": {"methods": ["topm", "knn", "prototype", "linprobe"]},
           "bootstrap": {"reps": 200, "seed": 0}, "min_per_class": 2, "min_per_class_probe": 3,
           "e5_sizes": [1, 2], "e5_seeds": 2}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def test_e0_and_e1_run(setup, monkeypatch):
    cfgp = str(setup / "config.yaml")
    monkeypatch.setattr(sys, "argv", ["build_gallery", "--config", cfgp, "--crop", "off",
                                      "--run-id", "e0"])
    load_script("build_gallery").main()
    e0 = json.loads((setup / "results/e0/metrics.json").read_text())
    assert e0["e0"]["n_images"] == 12 and "git_commit" in e0["meta"]

    monkeypatch.setattr(sys, "argv", ["run_loo", "--config", cfgp, "--crop", "off",
                                      "--run-id", "e1", "--e5"])
    load_script("run_loo").main()
    m = json.loads((setup / "results/e1/metrics.json").read_text())
    r = m["e1"]["fake/crop=off"]["scorers"]
    for method in ["topm", "knn", "prototype", "linprobe"]:
        assert r[method]["n"] == 12
        assert r[method]["acc"]["value"] >= 0.9
        assert r[method]["acc"]["n_blocks"] == 3
    assert m["e1_verdict"]["verdict"] == "TIẾP TỤC"
    assert m["e5"]["fake/crop=off"]["topm"]
    assert (setup / "results/e1/report_e1.md").exists()
    # cache: chạy lại không encode lại
    assert any((setup / "cache/emb/fake/off").glob("*.npy"))
