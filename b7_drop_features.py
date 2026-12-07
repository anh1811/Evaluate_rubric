#!/usr/bin/env python
"""So 3 cách tính expected trên output/hanhlt87/rubric_vqaf_full.json (không gọi API).

  cur : hiện tại — điểm nền từ 3a: max(2, 5 − Σ(1 − p_feature)); d* = max p_sai
  A   : bỏ 3a, điểm nền = 5; vẫn trộn theo p_gate
  B   : bỏ 3a, điểm nền = 2 + 3·(p − 0.5)/0.5; không trộn
  C   : giữ 3a; mọi câu chỉ trừ khi p_sai vượt vùng chết (0.6 → 0.9, đặt trước)
  D   : bỏ 3a; 3b/4/5 qua vùng chết
  E   : giữ 3a; d* = trung bình p_sai thay vì max
  F   : ngưỡng cứng 0.5 cho mọi câu (bản đang chạy)
Cả 3: vqaF < 0.5 → expected = 1.0 (như bản chính thức).

Chỉ số: AUC (dương = human 1), Pearson, Spearman, pairwise mọi cặp, tỉ lệ thắng cùng
prompt (tổng / cả hai qua cổng), điểm TB của ảnh human ≥ 4.
CI 95%: bootstrap theo chủ thể (concept), cặp được ghép TRƯỚC, bốc chủ thể thì lấy
hết cặp của chủ thể đó. Hiệu (biến thể − cur) bootstrap ghép cặp.

Chạy:  python b7_drop_features.py [đường_dẫn_json]
"""
import json
import random
import sys
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import pearsonr, spearmanr

PATH = sys.argv[1] if len(sys.argv) > 1 else "output/hanhlt87/rubric_vqaf_full.json"
B = int(__import__("os").environ.get("BOOT", "2000"))
SEED = 0
rows = json.load(open(PATH, encoding="utf-8"))


def exp_cur(r):
    p = r["p_gate_vqaf"]
    if p < 0.5:
        return 1.0
    base = max(2.0, 5.0 - sum(1.0 - x for x in r["p_features"]))
    passed = max(2.0, base - r["d3b"] - r["d4"] - r["d5"])
    return p * passed + (1 - p) * 1.0


def exp_A(r):
    p = r["p_gate_vqaf"]
    if p < 0.5:
        return 1.0
    passed = max(2.0, 5.0 - r["d3b"] - r["d4"] - r["d5"])
    return p * passed + (1 - p) * 1.0


def exp_B(r):
    p = r["p_gate_vqaf"]
    if p < 0.5:
        return 1.0
    base = 2.0 + 3.0 * min(1.0, (p - 0.5) / 0.5)
    return max(2.0, base - r["d3b"] - r["d4"] - r["d5"])


# ---- xử lý câu trả lời không chắc: vùng chết cố định + tổng hợp ít nhạy hơn max ----
LO, HI = 0.6, 0.9          # đặt TRƯỚC, không dò trên tập này: p_sai < 0.6 không trừ, > 0.9 trừ đủ


def dz(p_wrong):
    return min(1.0, max(0.0, (p_wrong - LO) / (HI - LO)))


def _d(lst, how):
    if not lst:
        return 0.0
    if how == "max":
        return max(lst)
    if how == "max_dz":
        return max(dz(x) for x in lst)
    if how == "mean":
        return sum(lst) / len(lst)
    if how == "max_thr":                      # cách người dùng đang chạy: p_sai < 0.5 không trừ
        return max((x if x >= 0.5 else 0.0) for x in lst)
    raise ValueError(how)


def _exp(r, feat, how):
    p = r["p_gate_vqaf"]
    if p < 0.5:
        return 1.0
    if feat == "none":
        base = 5.0
    elif feat == "dz":
        base = max(2.0, 5.0 - sum(dz(1.0 - x) for x in r["p_features"]))
    elif feat == "thr":
        base = max(2.0, 5.0 - sum((1.0 - x) if (1.0 - x) >= 0.5 else 0.0 for x in r["p_features"]))
    else:
        base = max(2.0, 5.0 - sum(1.0 - x for x in r["p_features"]))
    d = _d(r["p3b"], how) + _d(r["p4"], how) + _d(r["p5"], how)
    return p * max(2.0, base - d) + (1 - p) * 1.0


VARIANTS = {
    "cur": exp_cur,
    "A_bo3a": exp_A,
    "B_map": exp_B,
    # C: giữ 3a nhưng chỉ trừ khi mô hình CHẮC là sai (vùng chết), mọi thành phần
    "C_dz": lambda r: _exp(r, "dz", "max_dz"),
    # D: bỏ 3a + vùng chết cho 3b/4/5
    "D_bo3a_dz": lambda r: _exp(r, "none", "max_dz"),
    # E: giữ 3a, thay max bằng trung bình cho 3b/4/5 (max của ~10 câu nhiễu luôn cao)
    "E_mean": lambda r: _exp(r, "raw", "mean"),
    # F: ngưỡng cứng 0.5 (bản đang chạy) — p_sai < 0.5 không trừ, ≥ 0.5 trừ đúng p_sai.
    #    Nếu bản thật trừ 1 thay vì p_sai thì sửa dòng max_thr ở trên.
    "F_thr05": lambda r: _exp(r, "thr", "max_thr"),
}

# kiểm: cur phải khớp expected đã lưu
d = [abs(exp_cur(r) - r["expected"]) for r in rows]
print(f"kiểm cur vs expected lưu sẵn: max |Δ| = {max(d):.2e} (n={len(rows)})")

for r in rows:
    r["_score"] = {k: f(r) for k, f in VARIANTS.items()}
    r["_pass"] = r["p_gate_vqaf"] >= 0.5
    sheet, stem = r["id"].split("/")
    r["_side"] = "long" if sheet.endswith("_long") else "short"
    r["_group"] = f'{stem}|{r["_side"]}'          # cùng prompt = cùng cid_NN + cùng độ dài

concepts = sorted({r["concept"] for r in rows})

# ---- ghép cặp TRƯỚC, gắn chủ thể ----
all_pairs = defaultdict(list)       # concept -> [(i, j)] mọi cặp human khác điểm, cùng concept? -> không: mọi cặp
# pairwise mọi cặp: cặp gồm 2 ảnh bất kỳ; gán vào cả 2 chủ thể là sai -> gán cặp cho
# "khối" (concept_i, concept_j) và bốc theo chủ thể: cặp được lấy nếu CẢ HAI chủ thể được bốc.
idx = {id(r): k for k, r in enumerate(rows)}
pairs_any = []
for i, j in combinations(range(len(rows)), 2):
    if rows[i]["human"] != rows[j]["human"]:
        pairs_any.append((i, j))
same_pairs = defaultdict(list)       # concept -> [(i, j)] cùng prompt
groups = defaultdict(list)
for k, r in enumerate(rows):
    groups[r["_group"]].append(k)
for g, ks in groups.items():
    for i, j in combinations(ks, 2):
        if rows[i]["human"] != rows[j]["human"]:
            same_pairs[rows[i]["concept"]].append((i, j))


def pair_acc(pairs, v, only_both_pass=False):
    s = n = 0.0
    for i, j in pairs:
        if only_both_pass and not (rows[i]["_pass"] and rows[j]["_pass"]):
            continue
        dh = rows[i]["human"] - rows[j]["human"]
        dm = rows[i]["_score"][v] - rows[j]["_score"][v]
        s += 0.5 if dm == 0 else float((dh > 0) == (dm > 0))
        n += 1
    return s / n if n else float("nan"), int(n)


def auc(ks, v):
    pos = [rows[k]["_score"][v] for k in ks if rows[k]["human"] == 1.0]
    neg = [rows[k]["_score"][v] for k in ks if rows[k]["human"] > 1.0]
    if not pos or not neg:
        return float("nan")
    s = sum((p < q) + 0.5 * (p == q) for p in pos for q in neg)
    return s / (len(pos) * len(neg))


def metrics(sample_concepts, v):
    """sample_concepts: list chủ thể (có thể lặp) -> dict chỉ số."""
    cnt = defaultdict(int)
    for c in sample_concepts:
        cnt[c] += 1
    ks = [k for c in sample_concepts for k, r in enumerate(rows) if r["concept"] == c]
    h = np.array([rows[k]["human"] for k in ks])
    m = np.array([rows[k]["_score"][v] for k in ks])
    sp = [p for c in sample_concepts for p in same_pairs[c]]
    # pairwise mọi cặp: lấy cặp có cả 2 chủ thể được bốc, nhân số lần bốc
    ap = []
    for i, j in pairs_any:
        w = cnt[rows[i]["concept"]] * cnt[rows[j]["concept"]]
        ap.extend([(i, j)] * w)
    good = [rows[k]["_score"][v] for k in ks if rows[k]["human"] >= 4]
    return {
        "AUC": auc(ks, v),
        "Pearson": pearsonr(h, m)[0],
        "Spearman": spearmanr(h, m)[0],
        "PW_all": pair_acc(ap, v)[0],
        "WR_same": pair_acc(sp, v)[0],
        "WR_same_both_pass": pair_acc(sp, v, True)[0],
        "mean_exp_h>=4": float(np.mean(good)) if good else float("nan"),
    }


full = {v: metrics(concepts, v) for v in VARIANTS}
n_same = sum(len(x) for x in same_pairs.values())
n_bp = pair_acc([p for x in same_pairs.values() for p in x], "cur", True)[1]
print(f"n ảnh = {len(rows)}, cặp cùng prompt = {n_same}, trong đó cả hai qua cổng = {n_bp}")

rng = random.Random(SEED)
boot = {v: defaultdict(list) for v in VARIANTS}
diff = {v: defaultdict(list) for v in VARIANTS if v != "cur"}
for _ in range(B):
    s = [rng.choice(concepts) for _ in concepts]
    mv = {v: metrics(s, v) for v in VARIANTS}
    for v in VARIANTS:
        for k, x in mv[v].items():
            boot[v][k].append(x)
    for v in diff:
        for k in mv[v]:
            diff[v][k].append(mv[v][k] - mv["cur"][k])


def ci(xs):
    xs = [x for x in xs if x == x]
    return np.percentile(xs, 2.5), np.percentile(xs, 97.5)


keys = list(full["cur"])
print("\n=== Giá trị [CI 95% bootstrap theo chủ thể] ===")
for k in keys:
    line = f"{k:20s}"
    for v in VARIANTS:
        lo, hi = ci(boot[v][k])
        line += f" | {v}: {full[v][k]:.3f} [{lo:.3f}; {hi:.3f}]"
    print(line)

print("\n=== Hiệu so với cur (bootstrap ghép cặp) — CI không chứa 0 mới tính là khác ===")
for k in keys:
    line = f"{k:20s}"
    for v in diff:
        lo, hi = ci(diff[v][k])
        mark = " *" if lo > 0 or hi < 0 else ""
        line += f" | {v}−cur: {full[v][k] - full['cur'][k]:+.3f} [{lo:+.3f}; {hi:+.3f}]{mark}"
    print(line)

print("\nGhi chú: theo §15l, AUC expected dao động ~0,024 và winrate ~0,08 giữa các lần chạy;"
      " các biến thể ở đây dùng CÙNG lần chạy nên hiệu không chứa nhiễu endpoint,"
      " nhưng vẫn chứa nhiễu chọn mẫu (CI).")
