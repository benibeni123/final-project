"""
s41d_metrics.py — Stage 4.1 metrics from oof_clips.csv (protocol.json):
cross-fitted routing threshold, false routing of other-known clips, correct-routing recall,
clip macro-F1, per-class recall, source-level recall, stability, global-source bootstrap CIs,
orientation-strategy selection and backbone selection (pre-registered rules).
Outputs -> results/stage4_1/metrics_*.csv, selection.json
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from common import paths as P, safe_io

ROOT = P.P2_RESULTS / "stage4_1"
SUP = ["back_squat", "flat_bench"]
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
B, SEED = 2000, 42


def routed(d, tau):
    return d.pred.isin(SUP) & (d.p_pred >= tau)


def frr(d, tau):
    o = d[~d.label.isin(SUP)]
    return routed(o, tau).mean() if len(o) else np.nan


def pick_tau(d):
    for t in GRID:
        if frr(d, t) <= 0.05: return t
    return 1.01


def crossfit(d):
    d = d.copy(); d["tau"] = np.nan
    for k in d.fold.unique():
        d.loc[d.fold == k, "tau"] = pick_tau(d[d.fold != k])
    d["routed"] = d.pred.isin(SUP) & (d.p_pred >= d.tau)
    return d


def stats(d):
    o = d[~d.label.isin(SUP)]
    s = {"frr_other_known": o.routed.mean(),
         "route_recall_squat": (d[d.label == "back_squat"].routed & (d[d.label == "back_squat"].pred == "back_squat")).mean(),
         "route_recall_bench": (d[d.label == "flat_bench"].routed & (d[d.label == "flat_bench"].pred == "flat_bench")).mean(),
         "macro_f1": f1_score(d.label, d.pred, average="macro"),
         "clip_acc": (d.label == d.pred).mean(), "stability": d.frame_agree.mean()}
    s["route_recall_mean"] = (s["route_recall_squat"] + s["route_recall_bench"]) / 2
    return s


def boot(d, rng):
    srcs = d.global_source.unique(); g = {s: x for s, x in d.groupby("global_source")}
    vals = []
    for _ in range(B):
        dd = pd.concat([g[s] for s in rng.choice(srcs, len(srcs))], ignore_index=True)
        if dd.label.isin(SUP).sum() == 0 or (~dd.label.isin(SUP)).sum() == 0: continue
        vals.append(stats(dd))
    v = pd.DataFrame(vals)
    return {f"{c}_lo": v[c].quantile(.025) for c in v} | {f"{c}_hi": v[c].quantile(.975) for c in v}


def main():
    O = pd.read_csv(ROOT / "oof_clips.csv", encoding="utf-8-sig")
    rng = np.random.default_rng(SEED)
    rows, cls_rows, src_rows = [], [], []
    for (bb, st, cond), d in O.groupby(["backbone", "strategy", "condition"]):
        d = crossfit(d)
        r = dict(backbone=bb, strategy=st, condition=cond, clips=len(d), sources=d.global_source.nunique(),
                 tau_mean=d.groupby("fold").tau.first().mean(), **stats(d))
        if cond == "rotated" or st == "none":
            r.update(boot(d, rng))
        rows.append(r)
        if cond == "rotated":
            for lab, g in d.groupby("label"):
                sl = g.groupby("global_source").apply(lambda x: (x.pred == x.label).mean() > 0.5, include_groups=False)
                cls_rows.append(dict(backbone=bb, strategy=st, label=lab, clips=len(g), clip_recall=(g.pred == g.label).mean(),
                                     sources=len(sl), sources_correct=int(sl.sum())))
    M = pd.DataFrame(rows)
    safe_io.write_csv(M, ROOT / "metrics_summary.csv")
    C = pd.DataFrame(cls_rows)
    safe_io.write_csv(C, ROOT / "metrics_per_class_rotated.csv")

    # ---- orientation strategy selection (rotated simulation, mean over 7 backbones) ----
    R = M[M.condition == "rotated"]
    st = R.groupby("strategy")[["frr_other_known", "route_recall_mean", "macro_f1", "stability"]].mean()
    ok = st[st.frr_other_known <= 0.05]
    pool = ok if len(ok) else st
    chosen_st = pool.route_recall_mean.idxmax()
    # ---- backbone selection under the chosen strategy (rotated condition) ----
    b = R[R.strategy == chosen_st].set_index("backbone")
    okb = b[b.frr_other_known <= 0.05]
    poolb = okb if len(okb) else b
    best = poolb.route_recall_mean.idxmax()
    hw = (poolb.loc[best, "route_recall_mean_hi"] - poolb.loc[best, "route_recall_mean_lo"]) / 2
    within = poolb[poolb.route_recall_mean >= poolb.loc[best, "route_recall_mean"] - hw].index.tolist()
    sel = {"orientation_strategy_table": st.round(4).reset_index().to_dict("records"),
           "chosen_orientation_strategy": chosen_st,
           "strategies_meeting_frr_5pct": ok.index.tolist(),
           "backbone_table": b[["frr_other_known", "route_recall_squat", "route_recall_bench", "route_recall_mean",
                                "route_recall_mean_lo", "route_recall_mean_hi", "macro_f1", "stability"]].round(4)
                              .reset_index().to_dict("records"),
           "backbones_meeting_frr_5pct": okb.index.tolist(),
           "best_by_route_recall": best, "ci_half_width": round(float(hw), 4),
           "within_ci_of_best": within,
           "note": "final choice among 'within_ci_of_best' = cheapest by measured latency (s41e)"}
    safe_io.write_json(ROOT / "selection.json", sel)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(st.round(3))
    print(b[["frr_other_known", "route_recall_squat", "route_recall_bench", "route_recall_mean_lo",
             "route_recall_mean", "route_recall_mean_hi", "macro_f1", "stability", "tau_mean"]].round(3))
    print("chosen strategy:", chosen_st, "| best:", best, "| within CI:", within)


if __name__ == "__main__":
    main()
