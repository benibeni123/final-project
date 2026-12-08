"""
e2e3v2_evaluate.py — E2/E3 under protocol_amendment_v2.json (EXPLORATORY).
Same folds, rotations, classifiers, routing and cross-fitted tau as protocol_E2_E3.json;
features from clip_features_v2 (missingness indicators included; training-fold median imputation);
E3 gate is three-valued. Primary criterion r6of8; r8of8 run identically for comparison.
Output -> results/pose_e2e3/v2/<criterion>/...
"""
import json, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score
from common import paths as P, safe_io
import exercise_recognition.e2e3_evaluate as base
from exercise_recognition.s41d_metrics import SUP

warnings.filterwarnings("ignore")
CF = P.P2_RESULTS / "pose_e2e3" / "clip_features_v2"
OUT = P.P2_RESULTS / "pose_e2e3" / "v2"


def cols_v2(t, featset, orient):
    c = [x for x in t.columns if x.startswith(("mean_", "miss_"))]
    if featset == "temporal":
        c += [x for x in t.columns if x.split("_")[0] in ("p10", "p90", "rng", "std")]
    if orient == "invariant_only":
        c = [x for x in c if "_inv_" in x]
    return c


base.cols = cols_v2      # run_cv uses this (NaN -> training-fold median inside each fold)


def gate_v2(t):
    out = []
    for r in t.itertuples():
        if r.n_reliable < 3 or r.share_reliable < 0.5:
            out.append("unknown"); continue
        c = {"sq_hands": r.gate_share_upright_hands, "sq_knee": r.gate_knee_range,
             "bn_hor": r.gate_share_horizontal, "bn_knee": r.gate_knee_median, "bn_wr": r.gate_share_wr_above_sh}
        av = {k: not (isinstance(v, float) and np.isnan(v)) for k, v in c.items()}
        sq = av["sq_hands"] and av["sq_knee"] and c["sq_hands"] >= 0.7 and c["sq_knee"] >= 25
        bn = av["bn_hor"] and av["bn_knee"] and av["bn_wr"] and c["bn_hor"] >= 0.7 and c["bn_knee"] <= 150 and c["bn_wr"] >= 0.5
        if sq and bn: out.append("unknown")
        elif sq: out.append("back_squat")
        elif bn: out.append("flat_bench")
        elif all(av.values()): out.append("other")
        else: out.append("unknown")
    return out


def evaluate(crit, rng):
    T = {n: pd.read_csv(CF / crit / f"{n}.csv", encoding="utf-8-sig") for n in
         ["upright", "rot_assume_upright", "rot_cnn_orient", "rot_oracle", "aug_r1", "aug_r3"]}
    od = OUT / crit
    rows, preds = [], []
    for featset in ("static", "temporal"):
        for kind in ("logreg", "mlp"):
            for cond, orient, tr, te in [("upright", "full", [T["upright"]], T["upright"]),
                                         ("rotated", "invariant_only", [T["upright"]], T["rot_assume_upright"]),
                                         ("rotated", "assume_upright", [T["upright"]], T["rot_assume_upright"]),
                                         ("rotated", "cnn_orient", [T["upright"]], T["rot_cnn_orient"]),
                                         ("rotated", "train_aug", [T["upright"], T["aug_r1"], T["aug_r3"]], T["rot_assume_upright"]),
                                         ("rotated", "oracle(diag)", [T["upright"]], T["rot_oracle"])]:
                d = base.crossfit(base.run_cv(tr, te, featset, orient, kind))
                s = base.route_stats(d)
                if cond == "rotated" and orient != "oracle(diag)":
                    s["route_bench_lo"], s["route_bench_hi"] = base.boot_ci(d, rng, "route_bench")
                rows.append(dict(criterion=crit, condition=cond, orientation=orient, features=featset, classifier=kind, **s))
                preds.append(d.assign(condition=cond, orientation=orient, features=featset, classifier=kind))
    R = pd.DataFrame(rows); PR = pd.concat(preds)
    safe_io.write_csv(R, od / "e2_summary.csv"); safe_io.write_csv(PR, od / "e2_oof_clips.csv")
    cand = R[(R.condition == "rotated") & (R.orientation != "oracle(diag)")].copy()
    cand["route_mean"] = (cand.route_squat + cand.route_bench) / 2
    ok = cand[cand.frr_other_known <= 0.05]
    best = (ok if len(ok) else cand).sort_values(["route_mean", "macro_f1"], ascending=False).iloc[0]
    sel = lambda cond, orient: PR[(PR.condition == cond) & (PR.orientation == orient) &
                                  (PR.features == best.features) & (PR.classifier == best.classifier)]
    sp = sel("rotated", best.orientation)
    pc = pd.DataFrame([{"label": lab, "clips": len(g), "clip_recall": (g.pred == lab).mean(),
                        "sources": g.global_source.nunique(),
                        "sources_correct": int(sum((x.pred == lab).mean() > .5 for _, x in g.groupby("global_source"))),
                        "uncertain": (g.pred == "uncertain").mean()} for lab, g in sp.groupby("label")])
    safe_io.write_csv(pc, od / "e2_selected_per_class.csv")
    # source gap (upright, selected features/classifier)
    up = T["upright"].copy(); up["cfold"] = -1
    for f, (_, va) in enumerate(GroupKFold(5).split(up, groups=up.video_or_clip)):
        up.iloc[va, up.columns.get_loc("cfold")] = f
    labs = sorted(up.label.unique())
    dc = base.run_cv([up], up, best.features, "full", best.classifier, groups_col="cfold")
    ds = base.run_cv([up], up, best.features, "full", best.classifier)
    gap = {"clip_grouped_macro_f1": f1_score(dc.label, dc.pred, average="macro", labels=labs),
           "source_grouped_macro_f1": f1_score(ds.label, ds.pred, average="macro", labels=labs)}
    # missingness (usable frames, upright)
    miss = T["upright"][[c for c in T["upright"].columns if c.startswith("miss_")]].mean().sort_values(ascending=False)
    safe_io.write_csv(miss.rename("mean_missing_share").reset_index(), od / "missing_feature_rates.csv")
    # E3
    g_rows = []
    for cond, tab in (("upright", T["upright"]), ("rotated", T["rot_cnn_orient"])):
        g = tab[["video_or_clip", "label", "global_source", "fold"]].copy()
        g["gate"] = gate_v2(tab)
        g["pred"] = g.gate.where(g.gate.isin(SUP), "other"); g["routed"] = g.gate.isin(SUP); g["p_pred"] = 1.0
        s = base.route_stats(g); s["gate_unknown_rate"] = float((g.gate == "unknown").mean())
        g_rows.append(dict(condition=cond, method="E3 gate alone (3-valued)", **s))
        cl = sel(cond, best.orientation if cond == "rotated" else "full")
        m = cl.merge(g[["video_or_clip", "gate"]], left_on="clip", right_on="video_or_clip")
        m["routed"] = m.routed & (m.pred == m.gate)
        g_rows.append(dict(condition=cond, method="classifier AND gate (exploratory)", **base.route_stats(m)))
        g_rows.append(dict(condition=cond, method=f"pose classifier ({best.features}/{best.classifier})", **base.route_stats(cl)))
        safe_io.write_csv(g, od / f"e3_gate_clips_{cond}.csv")
        safe_io.write_csv(pd.crosstab(g.label, g.gate).reset_index(), od / f"e3_gate_crosstab_{cond}.csv")
    G = pd.DataFrame(g_rows)
    safe_io.write_csv(G, od / "e3_summary.csv")
    safe_io.write_json(od / "selection.json", {"selected": best.to_dict(), "source_gap": gap,
                                               "uncertain_clips_upright": int((T["upright"].n_reliable == 0).sum())})
    return R, pc, gap, G, best


def main():
    rng = np.random.default_rng(base.SEED)
    out = {}
    for crit in ("r6of8", "r8of8"):
        out[crit] = evaluate(crit, rng)
    M41 = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    cnn = []
    for cond, st in (("upright", "none"), ("rotated", "orient_head")):
        for bb in ("B0_imagenet", "V2S_imagenet"):
            d = base.crossfit(M41[(M41.backbone == bb) & (M41.strategy == st) & (M41.condition == cond)])
            cnn.append(dict(condition=cond, method=f"CNN {bb} ({st})", **base.route_stats(d)))
    C = pd.concat([pd.DataFrame(cnn)] + [out[c][3].assign(method=lambda x, c=c: c + ": " + x.method) for c in out], ignore_index=True)
    safe_io.write_csv(C, OUT / "comparison.csv")
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 30)
    for crit, (R, pc, gap, G, best) in out.items():
        print("=====", crit, "selected:", best.orientation, best.features, best.classifier, "| gap:", {k: round(v, 3) for k, v in gap.items()})
        print(R[["condition", "orientation", "features", "classifier", "frr_other_known", "route_squat", "route_bench",
                 "squat_to_bench", "bench_to_squat", "macro_f1", "uncertain_rate", "squat_sources_routed"]].round(3).to_string())
        print(pc.round(3).to_string())
    print(C.round(3).to_string())


if __name__ == "__main__":
    main()
