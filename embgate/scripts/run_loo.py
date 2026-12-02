#!/usr/bin/env python
"""E1 — leave-one-out trên ảnh thật, theo nhóm dễ nhầm; E5 — đường cong theo kích thước kho.

E1: với mỗi ảnh kho i (lớp t): bỏ i khỏi kho, chấm giữa các lớp {t} ∪ accept(t) ∪ confusables(t)
    có mặt trong kho. Đúng nếu pred ∈ correct(t).
    Bỏ qua (và đếm): lớp chỉ có 1 ảnh; nhóm chỉ còn 1 lớp có ảnh.
    Báo cáo: độ chính xác (CI bootstrap theo khối chủ thể), macro theo lớp, ma trận nhầm theo nhóm,
    silhouette trong nhóm, hình 2D từng nhóm, trang láng giềng.
    Điểm dừng: mọi encoder × crop (lấy scorer tốt nhất) có acc < loo_stop_acc -> đề xuất DỪNG.
E5 (--e5): bốc n ảnh/lớp (n ∈ e5_sizes, e5_seeds seed) làm kho, chấm phần còn lại.

    python scripts/run_loo.py --config config.yaml --encoders siglip2,dinov2,aimv2 --crop off,on [--e5]
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embgate.bootstrap import cluster_bootstrap  # noqa: E402
from embgate.config import load_config, load_subjects  # noqa: E402
from embgate.dataio import (dump_json, fmt_ci, load_gallery, parse_crop, parse_list,  # noqa: E402
                            run_dir, run_meta, save_table)
from embgate.embed import Models, embed_rows, stable_seed  # noqa: E402
from embgate.gate import evaluate  # noqa: E402
from embgate.scorers import Gallery  # noqa: E402
from embgate.viz import neighbors_html, scatter_group  # noqa: E402


def present_group(t, subjects, labels_present):
    return [c for c in subjects.group(t) if c in labels_present]


def score_queries(gal: Gallery, X_q, labels_q, paths_q, subjects, method, cfg, exclude_self):
    """exclude_self=True: X_q là chính kho (LOO). Trả (records, skipped Counter)."""
    sc = cfg.scorer
    counts = Counter(gal.labels.tolist())
    recs, skipped = [], Counter()
    for q in range(len(X_q)):
        t = labels_q[q]
        excl = q if exclude_self else None
        avail = counts.copy()
        if exclude_self:
            avail[t] -= 1
        if avail.get(t, 0) < 1:
            skipped["lớp chỉ có 1 ảnh"] += 1
            continue
        grp = [c for c in subjects.group(t) if avail.get(c, 0) > 0]
        if len(grp) < 2:
            skipped["nhóm không có lớp dễ nhầm nào trong kho"] += 1
            continue
        r = evaluate(gal, X_q[q], t, subjects, method, k=sc.k, m=sc.m, tau=sc.tau,
                     balance=sc.balance, min_per_class_probe=cfg.min_per_class_probe,
                     candidates="confusables", exclude=excl)
        if not r.applicable:
            skipped[f"{method} không áp dụng được"] += 1
            continue
        recs.append({"path": paths_q[q], "true": t, "pred": r.pred_class,
                     "correct": r.pred_class in subjects.correct(t), "p_target": r.p_target,
                     "margin": r.margin, "nn_sim": r.nn_sim, "group": "|".join(grp),
                     "neighbors": r.neighbors})
    return recs, skipped


def silhouette_by_group(X, labels, subjects):
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels)
    present = set(labels.tolist())
    out, seen = {}, set()
    for t in sorted(present):
        grp = tuple(sorted(c for c in subjects.group(t) if c in present))
        if len(grp) < 2 or grp in seen:
            continue
        seen.add(grp)
        m = np.isin(labels, grp)
        if m.sum() <= len(grp):
            continue
        out["|".join(grp)] = float(silhouette_score(X[m], labels[m], metric="cosine"))
    return out


def e1(cfg, subjects, gal_df, X, enc, crop_on, out: Path):
    lab = gal_df.subject_id.to_numpy(dtype=object)
    paths = gal_df.image_path.to_numpy(dtype=object)
    gal = Gallery(X, lab, paths)
    tag = f"{enc}/crop={'on' if crop_on else 'off'}"
    res, rows = {}, []
    sil = silhouette_by_group(X, lab, subjects)
    for method in cfg.scorer.methods:
        recs, skipped = score_queries(gal, X, lab, paths, subjects, method, cfg, exclude_self=True)
        if not recs:
            res[method] = {"n": 0, "skipped": dict(skipped)}
            continue
        df = pd.DataFrame(recs)
        corr = df.correct.to_numpy(float)
        acc = cluster_bootstrap(df.true.to_numpy(), lambda i: corr[i].mean() if len(i) else np.nan,
                                cfg.bootstrap.reps, cfg.bootstrap.seed)
        per_class = df.groupby("true").correct.mean()
        conf = {g: pd.crosstab(d.true, d.pred).to_dict(orient="index")
                for g, d in df.groupby("group")}
        res[method] = {"n": len(df), "n_classes": int(df.true.nunique()), "acc": acc,
                       "macro_acc": float(per_class.mean()), "per_class_acc": per_class.to_dict(),
                       "skipped": dict(skipped), "confusion_by_group": conf}
        df.insert(0, "config", tag)
        df.insert(1, "method", method)
        rows.append(df)
        if method == cfg.scorer.methods[0]:
            safe = tag.replace("/", "_").replace("=", "")
            neighbors_html([{"query": r["path"], "target": r["true"], "pred": r["pred"],
                             "correct": r["correct"],
                             "note": f"p_target={r['p_target']:.2f} margin={r['margin']:.3f}",
                             "neighbors": r["neighbors"]}
                            for r in sorted(recs, key=lambda r: r["correct"])],
                           out / f"neighbors_e1_{safe}_{method}.html",
                           f"E1 LOO — {tag} — {method}")
    # hình 2D từng nhóm
    figs = []
    present = set(lab.tolist())
    seen = set()
    for t in sorted(present):
        grp = tuple(sorted(c for c in subjects.group(t) if c in present))
        if len(grp) < 2 or grp in seen:
            continue
        seen.add(grp)
        m = np.isin(lab, grp)
        safe = f"{enc}_{'on' if crop_on else 'off'}_{'-'.join(grp)}"[:150]
        f = scatter_group(X[m], lab[m], f"{tag}: {', '.join(grp)}", out / f"umap_{safe}.png")
        if f:
            figs.append(f.name)
    return res, sil, figs, rows


def e5(cfg, subjects, gal_df, X, enc, crop_on):
    lab = gal_df.subject_id.to_numpy(dtype=object)
    paths = gal_df.image_path.to_numpy(dtype=object)
    counts = Counter(lab.tolist())
    out = {}
    for method in cfg.scorer.methods:
        out[method] = {}
        for n in cfg.e5_sizes:
            accs, nq = [], []
            for s in range(cfg.e5_seeds):
                rng = np.random.default_rng(stable_seed(cfg.bootstrap.seed, enc, crop_on, n, s))
                in_g = np.zeros(len(lab), bool)
                for c, nc in counts.items():
                    idx = np.flatnonzero(lab == c)
                    in_g[rng.choice(idx, size=min(n, nc), replace=False)] = True
                elig = {c for c, nc in counts.items() if nc > n}
                q = np.flatnonzero(~in_g & np.isin(lab, list(elig)))
                if len(q) == 0:
                    continue
                g = Gallery(X[in_g], lab[in_g], paths[in_g])
                recs, _ = score_queries(g, X[q], lab[q], paths[q], subjects, method, cfg, False)
                if recs:
                    accs.append(np.mean([r["correct"] for r in recs]))
                    nq.append(len(recs))
            if accs:
                out[method][n] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
                                  "seeds": len(accs), "queries_per_seed": int(np.mean(nq))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--encoders", default=None)
    ap.add_argument("--crop", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--e5", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    subjects = load_subjects(cfg)
    gal_df = load_gallery(cfg)
    unknown = sorted(set(gal_df.subject_id) - set(subjects.confusables))
    if unknown:
        print(f"!! {len(unknown)} lớp kho không có trong rubric/confusables.yaml (không có nhóm "
              f"dễ nhầm -> bị bỏ qua trong E1): {unknown}")
    out = run_dir(cfg, a.run_id, "e1")
    models = Models(cfg)
    encs, crops = parse_list(a.encoders, cfg.encoders), parse_crop(a.crop)

    metrics, all_rows = {"e1": {}, "e5": {}}, []
    md = ["# E1 — Leave-one-out trên ảnh thật (nhóm dễ nhầm)\n",
          f"Kho: {len(gal_df)} ảnh, {gal_df.subject_id.nunique()} lớp. Bootstrap theo khối chủ thể "
          f"{cfg.bootstrap.reps} lần, seed {cfg.bootstrap.seed}. Điểm dừng: acc < "
          f"{100 * cfg.loo_stop_acc:.0f}% ở mọi encoder × crop.\n",
          "| encoder × crop | scorer | n ảnh | n lớp | acc [CI 95%] | macro acc | bỏ qua |",
          "|---|---|---|---|---|---|---|"]
    best = {}
    for enc in encs:
        for crop_on in crops:
            tag = f"{enc}/crop={'on' if crop_on else 'off'}"
            X, _ = embed_rows(gal_df.image_path.tolist(), gal_df.subject_id.tolist(), cfg, enc,
                              crop_on, models, gal_df.bbox.tolist())
            res, sil, figs, rows = e1(cfg, subjects, gal_df, X, enc, crop_on, out)
            metrics["e1"][tag] = {"scorers": res, "silhouette_by_group": sil, "figures": figs}
            all_rows += rows
            for mth, r in res.items():
                sk = ", ".join(f"{k}: {v}" for k, v in r["skipped"].items()) or "—"
                if r["n"] == 0:
                    md.append(f"| {tag} | {mth} | 0 | — | n/a | n/a | {sk} |")
                    continue
                md.append(f"| {tag} | {mth} | {r['n']} | {r['n_classes']} | {fmt_ci(r['acc'])} | "
                          f"{100 * r['macro_acc']:.1f}% | {sk} |")
                v = r["acc"]["value"]
                if tag not in best or v > best[tag][1]:
                    best[tag] = (mth, v)
            if a.e5:
                metrics["e5"][tag] = e5(cfg, subjects, gal_df, X, enc, crop_on)

    md.append("\n## Silhouette trong nhóm (cosine)\n")
    for tag, m in metrics["e1"].items():
        for g, v in m["silhouette_by_group"].items():
            md.append(f"- {tag} · {g}: {v:.3f}")

    if best:
        passed = {t: b for t, b in best.items() if b[1] >= cfg.loo_stop_acc}
        verdict = ("TIẾP TỤC" if passed else "DỪNG hướng embedding làm cổng (chỉ giữ cho chẩn đoán dữ liệu)")
        metrics["e1_verdict"] = {"best_per_config": best, "passed": list(passed), "verdict": verdict}
        md.append(f"\n## Kết luận E1 (đề xuất, cần thống nhất): **{verdict}**\n")
        for t, (m_, v) in sorted(best.items(), key=lambda kv: -kv[1][1]):
            md.append(f"- {t}: tốt nhất {m_} = {100 * v:.1f}%" + (" ✓" if v >= cfg.loo_stop_acc else ""))
    else:
        md.append("\n## Kết luận E1: **không chấm được ảnh nào** — kho cần ≥ 2 ảnh/lớp và ≥ 2 lớp "
                  "trong cùng nhóm dễ nhầm.")
        metrics["e1_verdict"] = {"verdict": "không đủ dữ liệu"}

    if metrics["e5"]:
        md.append("\n# E5 — Độ chính xác theo số ảnh/lớp trong kho\n")
        md.append("| config | scorer | " + " | ".join(f"n={n}" for n in cfg.e5_sizes) + " |")
        md.append("|---|---|" + "---|" * len(cfg.e5_sizes))
        for tag, byM in metrics["e5"].items():
            for mth, byN in byM.items():
                cells = [(f"{100 * byN[n]['acc_mean']:.1f}±{100 * byN[n]['acc_std']:.1f} "
                          f"(q={byN[n]['queries_per_seed']})") if n in byN else "—"
                         for n in cfg.e5_sizes]
                md.append(f"| {tag} | {mth} | " + " | ".join(cells) + " |")

    dump_json({"meta": run_meta(cfg, {"encoders": encs, "crop": crops,
                                      "gallery_size": len(gal_df)}), **metrics},
              out / "metrics.json")
    if all_rows:
        save_table(pd.concat(all_rows, ignore_index=True), out / "per_image")
    (out / "report_e1.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[done] -> {out}")


if __name__ == "__main__":
    main()
