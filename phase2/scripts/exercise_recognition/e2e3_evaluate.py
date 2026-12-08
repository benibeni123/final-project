"""
e2e3_evaluate.py — E2 (pose-only classifiers) and E3 (a-priori biomechanical gate) on the Stage 4.1
development folds; compares with the Stage 4.1 CNN baseline (protocol_E2_E3.json).
Output -> results/pose_e2e3/{e2_*.csv, e3_*.csv, comparison.csv, selection.json}
"""
import json, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from common import paths as P, safe_io
from exercise_recognition.s41d_metrics import pick_tau, SUP

warnings.filterwarnings("ignore")
ROOT = P.P2_RESULTS / "pose_e2e3"
CF = ROOT / "clip_features"
B, SEED = 2000, 42


def model(kind):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=3000, random_state=SEED))


def cols(t, featset, orient):
    c = [x for x in t.columns if x.startswith("mean_")]
    if featset == "temporal":
        c += [x for x in t.columns if x.split("_")[0] in ("p10", "p90", "rng", "std")]
    if orient == "invariant_only":
        c = [x for x in c if "_inv_" in x]
    return c


def run_cv(train_tabs, test_tab, featset, orient, kind, groups_col="fold"):
    """train_tabs: list of tables used for training (augmentation); test_tab: evaluation table."""
    c = cols(test_tab, featset, orient)
    classes = sorted(test_tab.label.unique())
    out = []
    folds = sorted(test_tab[groups_col].unique())
    for k in folds:
        tr = pd.concat([t[(t[groups_col] != k) & (t.n_reliable > 0)] for t in train_tabs])
        te = test_tab[test_tab[groups_col] == k]
        med = tr[c].median()
        m = model(kind).fit(tr[c].fillna(med).values, tr.label.values)
        ok = te.n_reliable > 0
        pr = np.zeros((len(te), len(classes)))
        if ok.any():
            p = m.predict_proba(te.loc[ok, c].fillna(med).values)
            for i, cl in enumerate(m.classes_): pr[ok.values, classes.index(cl)] = p[:, i]
        for i, (_, r) in enumerate(te.iterrows()):
            if not ok.iloc[i]:
                out.append(dict(clip=r.video_or_clip, fold=k, global_source=r.global_source, label=r.label,
                                pred="uncertain", p_pred=0.0)); continue
            a = int(pr[i].argmax())
            out.append(dict(clip=r.video_or_clip, fold=k, global_source=r.global_source, label=r.label,
                            pred=classes[a], p_pred=float(pr[i, a])))
    return pd.DataFrame(out)


def crossfit(d):
    d = d.copy(); d["tau"] = np.nan
    for k in d.fold.unique():
        d.loc[d.fold == k, "tau"] = pick_tau(d[d.fold != k])
    d["routed"] = d.pred.isin(SUP) & (d.p_pred >= d.tau)
    return d


def route_stats(d, routed_col="routed"):
    o = d[~d.label.isin(SUP)]; sq = d[d.label == "back_squat"]; bn = d[d.label == "flat_bench"]
    r = d[routed_col]
    return {"frr_other_known": float((r & ~d.label.isin(SUP))[~d.label.isin(SUP)].mean()),
            "route_squat": float((r & (d.pred == "back_squat"))[d.label == "back_squat"].mean()),
            "route_bench": float((r & (d.pred == "flat_bench"))[d.label == "flat_bench"].mean()),
            "squat_to_bench": float((r & (d.pred == "flat_bench"))[d.label == "back_squat"].mean()),
            "bench_to_squat": float((r & (d.pred == "back_squat"))[d.label == "flat_bench"].mean()),
            "macro_f1": f1_score(d.label, d.pred, average="macro", labels=sorted(d.label.unique())),
            "uncertain_rate": float((d.pred == "uncertain").mean()),
            "squat_sources_routed": f"{int(sq[r[d.label == 'back_squat']].global_source.nunique())}/{sq.global_source.nunique()}"}


def boot_ci(d, rng, key):
    srcs = d.global_source.unique(); g = {s: x for s, x in d.groupby("global_source")}; v = []
    for _ in range(B):
        dd = pd.concat([g[s] for s in rng.choice(srcs, len(srcs))], ignore_index=True)
        if (dd.label == "flat_bench").any() and (~dd.label.isin(SUP)).any():
            v.append(route_stats(dd)[key])
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def gate(t):
    pred = []
    for r in t.itertuples():
        if r.n_reliable < 3 or r.share_reliable < 0.5: pred.append("unknown"); continue
        sq = r.gate_share_upright_hands >= 0.7 and r.gate_knee_range >= 25
        bn = r.gate_share_horizontal >= 0.7 and r.gate_knee_median <= 150 and r.gate_share_wr_above_sh >= 0.5
        pred.append("unknown" if (sq and bn) else "back_squat" if sq else "flat_bench" if bn else "other")
    return pred


def main():
    rng = np.random.default_rng(SEED)
    T = {n: pd.read_csv(CF / f"{n}.csv", encoding="utf-8-sig") for n in
         ["upright", "rot_assume_upright", "rot_cnn_orient", "rot_oracle", "aug_r1", "aug_r3"]}
    configs = []
    for featset in ("static", "temporal"):
        for kind in ("logreg", "mlp"):
            configs += [("upright", "full", featset, kind, [T["upright"]], T["upright"]),
                        ("rotated", "invariant_only", featset, kind, [T["upright"]], T["rot_assume_upright"]),
                        ("rotated", "assume_upright", featset, kind, [T["upright"]], T["rot_assume_upright"]),
                        ("rotated", "cnn_orient", featset, kind, [T["upright"]], T["rot_cnn_orient"]),
                        ("rotated", "train_aug", featset, kind, [T["upright"], T["aug_r1"], T["aug_r3"]], T["rot_assume_upright"]),
                        ("rotated", "oracle(diag)", featset, kind, [T["upright"]], T["rot_oracle"])]
    rows, preds = [], []
    for cond, orient, featset, kind, tr, te in configs:
        d = crossfit(run_cv(tr, te, featset, orient, kind))
        s = route_stats(d)
        if cond == "rotated" and orient != "oracle(diag)":
            s["route_bench_lo"], s["route_bench_hi"] = boot_ci(d, rng, "route_bench")
        rows.append(dict(condition=cond, orientation=orient, features=featset, classifier=kind, **s))
        preds.append(d.assign(condition=cond, orientation=orient, features=featset, classifier=kind))
        print(cond, orient, featset, kind, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    R = pd.DataFrame(rows); PR = pd.concat(preds)
    safe_io.write_csv(R, ROOT / "e2_summary.csv"); safe_io.write_csv(PR, ROOT / "e2_oof_clips.csv")

    # ---- selection (rotated, Stage 4.1 rule; oracle excluded) ----
    cand = R[(R.condition == "rotated") & (R.orientation != "oracle(diag)")].copy()
    cand["route_mean"] = (cand.route_squat + cand.route_bench) / 2
    ok = cand[cand.frr_other_known <= 0.05]
    best = (ok if len(ok) else cand).sort_values(["route_mean", "macro_f1"], ascending=False).iloc[0]

    # ---- per-class recall for the selected config ----
    sp = PR[(PR.condition == "rotated") & (PR.orientation == best.orientation) & (PR.features == best.features) & (PR.classifier == best.classifier)]
    pc = sp.groupby("label").apply(lambda g: pd.Series({"clips": len(g), "clip_recall": (g.pred == g.label).mean(),
             "sources": g.global_source.nunique(),
             "sources_correct": int(g.groupby("global_source").apply(lambda x: (x.pred == x.label).mean() > .5, include_groups=False).sum()),
             "uncertain": (g.pred == "uncertain").mean()}), include_groups=False).reset_index()
    safe_io.write_csv(pc, ROOT / "e2_selected_per_class.csv")

    # ---- source gap diagnostic (upright, logreg, same features as selected) ----
    up = T["upright"].copy()
    gk = GroupKFold(5); up["cfold"] = -1
    for f, (_, va) in enumerate(gk.split(up, groups=up.video_or_clip)): up.iloc[va, up.columns.get_loc("cfold")] = f
    dc = run_cv([up], up, best.features, "full", best.classifier, groups_col="cfold")
    ds = run_cv([up], up, best.features, "full", best.classifier)
    gap = {"clip_grouped_macro_f1": f1_score(dc.label, dc.pred, average="macro", labels=sorted(up.label.unique())),
           "source_grouped_macro_f1": f1_score(ds.label, ds.pred, average="macro", labels=sorted(up.label.unique())),
           "note": "clip-grouped folds let clips of the same source appear in training"}

    # ---- E3 gate ----
    g_rows = []
    for cond, tab in (("upright", T["upright"]), ("rotated", T["rot_cnn_orient"])):
        g = tab[["video_or_clip", "label", "global_source", "fold"]].copy()
        g["gate"] = gate(tab)
        g["pred"] = g.gate.where(g.gate.isin(SUP), "other"); g["routed"] = g.gate.isin(SUP); g["p_pred"] = 1.0
        s_gate = route_stats(g)
        s_gate["gate_unknown_rate"] = float((g.gate == "unknown").mean())
        g_rows.append(dict(condition=cond, method="E3 gate alone", **s_gate))
        # classifier AND gate (exploratory)
        orient = best.orientation if cond == "rotated" else "full"
        cl = PR[(PR.condition == cond) & (PR.orientation == orient) & (PR.features == best.features) & (PR.classifier == best.classifier)]
        m = cl.merge(g[["video_or_clip", "gate"]], left_on="clip", right_on="video_or_clip")
        m["routed"] = m.routed & (m.pred == m.gate)
        g_rows.append(dict(condition=cond, method="classifier AND gate (exploratory)", **route_stats(m)))
        g_rows.append(dict(condition=cond, method=f"E2 selected ({best.features}/{best.classifier})", **route_stats(cl)))
        safe_io.write_csv(g, ROOT / f"e3_gate_clips_{cond}.csv")
        gt = pd.crosstab(g.label, g.gate)
        safe_io.write_csv(gt.reset_index(), ROOT / f"e3_gate_crosstab_{cond}.csv")
    G = pd.DataFrame(g_rows)
    safe_io.write_csv(G, ROOT / "e3_summary.csv")

    # ---- CNN baseline (Stage 4.1, same folds, same clips) ----
    M41 = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    cnn = []
    for cond, st in (("upright", "none"), ("rotated", "orient_head")):
        for bb in ("B0_imagenet", "V2S_imagenet"):
            d = crossfit(M41[(M41.backbone == bb) & (M41.strategy == st) & (M41.condition == cond)])
            cnn.append(dict(condition=cond, method=f"CNN {bb} ({st})", **route_stats(d)))
    C = pd.concat([pd.DataFrame(cnn), G], ignore_index=True)
    safe_io.write_csv(C, ROOT / "comparison.csv")
    safe_io.write_json(ROOT / "selection.json", {"selected": best.to_dict(), "source_gap": gap})
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(R.round(3).to_string()); print(pc.round(3).to_string()); print(gap); print(C.round(3).to_string())
    print(pd.crosstab(pd.read_csv(ROOT / "e3_gate_clips_rotated.csv").label, pd.read_csv(ROOT / "e3_gate_clips_rotated.csv").gate))


if __name__ == "__main__":
    main()
