import numpy as np
import pytest

from embgate.config import Subjects
from embgate.encoders import l2norm
from embgate.gate import evaluate
from embgate.scorers import Gallery, raw_scores, softmax_scores, temperature

METHODS = ["knn", "topm", "prototype", "linprobe"]


def two_classes(n_a=20, n_b=20, d=32, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    ca, cb = l2norm(rng.normal(size=d)), l2norm(rng.normal(size=d))
    A = l2norm(ca + noise * rng.normal(size=(n_a, d)))
    B = l2norm(cb + noise * rng.normal(size=(n_b, d)))
    gal = Gallery(np.vstack([A, B]), ["a"] * n_a + ["b"] * n_b)
    return gal, ca, cb, rng


def pred(method, gal, x, **kw):
    s = raw_scores(method, gal, x, ["a", "b"], min_per_class_probe=kw.pop("min_probe", 10), **kw)
    p = softmax_scores(s, temperature(method, 0.05))
    return max(p, key=p.get), p


@pytest.mark.parametrize("method", METHODS)
def test_all_scorers_separate_two_clear_classes(method):
    gal, ca, cb, rng = two_classes()
    for _ in range(20):
        xa = l2norm(ca + 0.15 * rng.normal(size=ca.shape))
        xb = l2norm(cb + 0.15 * rng.normal(size=cb.shape))
        assert pred(method, gal, xa)[0] == "a"
        assert pred(method, gal, xb)[0] == "b"


def dup_gallery(n_b):
    """a = e1 (1 ảnh); b = n_b bản gần như trùng của e2; truy vấn cách đều a và b."""
    rng = np.random.default_rng(0)
    d = 16
    a, b = np.eye(d)[0], np.eye(d)[1]
    B = l2norm(b + 1e-4 * rng.normal(size=(n_b, d)))
    gal = Gallery(np.vstack([a[None], B]), ["a"] + ["b"] * n_b)
    return gal, l2norm(a + b), rng


@pytest.mark.parametrize("method", ["topm", "knn"])
def test_balance_does_not_favor_big_class(method):
    # nhân lớp b từ 1 lên 50 ảnh (cùng một dáng) không được kéo xác suất về phía b
    g1, q, _ = dup_gallery(1)
    g50, _, _ = dup_gallery(50)
    _, p1 = pred(method, g1, q, balance=True, k=5)
    _, p50 = pred(method, g50, q, balance=True, k=5)
    assert abs(p50["b"] - p1["b"]) < 0.02
    assert p50["b"] < 0.55


@pytest.mark.parametrize("method", ["topm", "knn"])
def test_small_class_queries_still_assigned(method):
    gal, ca, cb, rng = two_classes(n_a=1, n_b=50, noise=0.05)
    for _ in range(20):
        xa = l2norm(gal.X[0] + 0.05 * rng.normal(size=ca.shape))
        assert pred(method, gal, xa, balance=True, k=5)[0] == "a"


def test_knn_unbalanced_favors_big_class_as_control():
    g50, q, _ = dup_gallery(50)
    _, p = pred("knn", g50, q, balance=False, k=5)
    assert p["b"] > 0.9


def test_linprobe_not_applicable_with_few_images():
    gal, *_ = two_classes(n_a=3, n_b=20)
    assert raw_scores("linprobe", gal, gal.X[0], ["a", "b"], min_per_class_probe=10) is None


def test_exclude_for_loo():
    gal, *_ = two_classes(n_a=5, n_b=5)
    r = evaluate(gal, gal.X[0], "a", Subjects({"a": ["b"]}), "topm", m=1, exclude=0)
    assert r.nn_sim < 0.999          # không tự khớp với chính nó
    assert all(nb["sim"] < 0.999 for nb in r.neighbors)
