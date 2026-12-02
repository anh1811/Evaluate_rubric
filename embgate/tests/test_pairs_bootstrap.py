import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from embgate.bootstrap import block_index, cluster_bootstrap, indices_for  # noqa: E402
from embgate.metrics import nanmean  # noqa: E402
from embgate.pairs import build_pairs, pair_outcomes  # noqa: E402


def fake_df():
    """3 khối A, B, C; mỗi khối 2 prompt × 3 ảnh, điểm người khác nhau trong prompt."""
    rows = []
    for g in "ABC":
        for p in range(2):
            for k, h in enumerate([1.0, 3.0, 4.5]):
                rows.append({"concept_group": g, "prompt_id": f"{g}{p}", "img": f"{g}{p}_{k}",
                             "human_mean": h + 0.1 * p})
    return pd.DataFrame(rows)


def test_resampled_pairs_are_prebuilt_and_counted_by_block():
    df = fake_df()
    pairs = build_pairs(df)
    n_per = pairs.groupby("group").size().to_dict()
    assert n_per == {"A": 6, "B": 6, "C": 6}

    bidx = block_index(pairs["group"].to_numpy())
    idx = indices_for(["A", "A", "B"], bidx)
    assert len(idx) == 2 * n_per["A"] + n_per["B"]

    original = set(zip(pairs["i"], pairs["j"]))
    sampled = pairs.iloc[idx]
    # mọi cặp trong mẫu đều là cặp gốc: không có cặp chéo giữa hai bản sao của A
    assert set(zip(sampled["i"], sampled["j"])) <= original
    # mỗi cặp nằm trong một prompt duy nhất
    assert (df.loc[sampled["i"], "prompt_id"].to_numpy()
            == df.loc[sampled["j"], "prompt_id"].to_numpy()).all()

    # đối chứng: bốc ẢNH rồi mới ghép sẽ tạo cặp giả (A bị bốc 2 lần -> 6 ảnh/prompt)
    naive = 0
    for p in ["A0", "A1"]:
        imgs = list(df.index[df.prompt_id == p]) * 2
        naive += sum(1 for a, b in itertools.combinations(imgs, 2)
                     if df.human_mean[a] != df.human_mean[b])
    assert naive > 2 * n_per["A"]


def test_human_vs_itself_pairwise_is_one():
    df = fake_df()
    pairs = build_pairs(df)
    out = pair_outcomes(pairs, df["human_mean"].to_numpy())
    assert np.all(out == 1.0)
    res = cluster_bootstrap(pairs["group"].to_numpy(), lambda i: nanmean(out[i]), reps=200, seed=0)
    assert res["value"] == 1.0 and res["lo"] == 1.0 and res["hi"] == 1.0


def test_ties_give_half_and_reverse_gives_zero():
    df = fake_df()
    pairs = build_pairs(df)
    assert np.all(pair_outcomes(pairs, np.zeros(len(df))) == 0.5)
    assert np.all(pair_outcomes(pairs, -df["human_mean"].to_numpy()) == 0.0)


def test_equal_human_scores_not_paired():
    df = pd.DataFrame({"concept_group": ["A"] * 3, "prompt_id": ["p"] * 3,
                       "human_mean": [2.0, 2.0, 3.0]})
    assert len(build_pairs(df)) == 2
