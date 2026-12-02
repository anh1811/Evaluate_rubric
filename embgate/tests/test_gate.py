import inspect
import re

import numpy as np

import embgate.gate as gate_mod
from embgate.config import Subjects
from embgate.encoders import l2norm
from embgate.gate import (DECISIONS, PASS_TO_VLM, REJECT_CONFUSABLE, REJECT_FAR, GateResult,
                          calibrate, decide, evaluate)
from embgate.scorers import Gallery

SUBJ = Subjects(confusables={"ao_dai_nam": ["ao_ngu_than", "ao_dai"]},
                accept={"ao_dai_nam": ["ao_ngu_than"]})


def gallery(seed=0, d=16):
    rng = np.random.default_rng(seed)
    cs = {c: l2norm(rng.normal(size=d)) for c in ["ao_dai_nam", "ao_ngu_than", "ao_dai"]}
    X, y = [], []
    for c, mu in cs.items():
        for _ in range(6):
            X.append(l2norm(mu + 0.1 * rng.normal(size=d)))
            y.append(c)
    return Gallery(np.array(X), y), cs, rng


def test_no_accept_state_anywhere():
    src = inspect.getsource(gate_mod)
    assert not re.search(r"""["']ACCEPT""", src)
    assert set(DECISIONS) == {REJECT_FAR, REJECT_CONFUSABLE, PASS_TO_VLM}


def test_decide_outputs_only_reject_or_pass_on_random_inputs():
    gal, cs, rng = gallery()
    for method in ["knn", "topm", "prototype"]:
        for _ in range(50):
            x = l2norm(rng.normal(size=16))
            r = evaluate(gal, x, "ao_dai_nam", SUBJ, method)
            for tf in [None, -1.0, 0.0, 0.5, 2.0]:
                for dl in [None, 0.0, 0.05, 1.0]:
                    assert decide(r, SUBJ, tf, dl) in DECISIONS


def test_accept_as_correct_counts_as_correct():
    gal, cs, rng = gallery()
    x = l2norm(cs["ao_ngu_than"] + 0.05 * rng.normal(size=16))
    for method in ["knn", "topm", "prototype"]:
        r = evaluate(gal, x, "ao_dai_nam", SUBJ, method)
        assert r.pred_class == "ao_ngu_than"
        assert r.p_target > 0.9                      # ngũ thân được tính vào p_target
        assert r.margin > 0                          # đúng so với lớp sai duy nhất (áo dài)
        assert decide(r, SUBJ, tau_far=0.0, delta=0.0) == PASS_TO_VLM


def test_confusable_and_far_rejects():
    gal, cs, rng = gallery()
    x = l2norm(cs["ao_dai"] + 0.05 * rng.normal(size=16))
    r = evaluate(gal, x, "ao_dai_nam", SUBJ, "topm")
    assert r.pred_class == "ao_dai" and r.margin < 0
    assert decide(r, SUBJ, tau_far=None, delta=0.0) == REJECT_CONFUSABLE
    assert decide(r, SUBJ, tau_far=None, delta=10.0) == PASS_TO_VLM
    assert decide(r, SUBJ, tau_far=r.nn_sim + 0.01, delta=None) == REJECT_FAR


def test_calibrate_respects_budget():
    gal, cs, rng = gallery()
    res, ok = [], []
    for c in ["ao_dai_nam", "ao_ngu_than", "ao_dai"]:
        for _ in range(40):
            x = l2norm(cs[c] + 0.12 * rng.normal(size=16))
            res.append(evaluate(gal, x, "ao_dai_nam", SUBJ, "topm"))
            ok.append(c != "ao_dai")
    cal = calibrate(res, ok, SUBJ, max_false_reject=0.05)
    assert cal["false_reject_dev"] <= 0.05
    caught = np.mean([decide(r, SUBJ, cal["tau_far"], cal["delta"]) != PASS_TO_VLM
                      for r, o in zip(res, ok) if not o])
    assert caught > 0.5


def test_gate_result_has_no_accept_field_value():
    r = GateResult("a", "topm", 1.0, 1.0, "a", 1.0)
    assert r.decision == PASS_TO_VLM
