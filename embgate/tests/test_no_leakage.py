import numpy as np
from PIL import Image

from embgate.cache import file_sha1
from embgate.encoders import l2norm
from embgate.leakage import check_leakage, within_near_duplicates


def test_hash_duplicate_detected(tmp_path):
    rng = np.random.default_rng(0)
    arr = (rng.random((32, 32, 3)) * 255).astype("uint8")
    a, b, c = tmp_path / "a.png", tmp_path / "copy_of_a.png", tmp_path / "c.png"
    Image.fromarray(arr).save(a)
    b.write_bytes(a.read_bytes())
    Image.fromarray(255 - arr).save(c)
    g, e = [file_sha1(str(a))], [file_sha1(str(c)), file_sha1(str(b))]
    X = np.eye(2, dtype=np.float32)
    r = check_leakage(g, e, X[:1], X[1:], thr=0.97)
    assert r["hash_dups"] == [(0, 1)] and not r["ok"]


def test_embedding_near_duplicate_detected():
    rng = np.random.default_rng(1)
    Xg = l2norm(rng.normal(size=(10, 64)))
    near = l2norm(Xg[3] + 0.01 * rng.normal(size=64))
    far = l2norm(rng.normal(size=(5, 64)))
    Xe = np.vstack([far, near[None]])
    r = check_leakage(["g"] * 10, ["e"] * 6, Xg, Xe, thr=0.97)
    assert [(i, j) for i, j, _ in r["near_dups"]] == [(3, 5)]
    assert not r["ok"]
    assert check_leakage(["g"] * 10, ["e"] * 5, Xg, far, thr=0.97)["ok"]


def test_within_gallery_near_dups():
    X = l2norm(np.array([[1, 0, 0], [1, 0.01, 0], [0, 1, 0]], dtype=np.float32))
    assert [(i, j) for i, j, _ in within_near_duplicates(X, 0.95)] == [(0, 1)]
