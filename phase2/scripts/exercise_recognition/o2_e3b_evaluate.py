"""
o2_e3b_evaluate.py — O2 (orientation from image, no metadata) and E3b (knee-free bench gate)
per protocol_v3_orientation_E3b.json. Development pool only; no new pose inference.
Output -> results/pose_e2e3/v3/{o2_*.csv/json, e3b_*.csv}
"""
import json, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io
import exercise_recognition.e2e3v2_evaluate as v2            # sets base.cols = cols_v2
import exercise_recognition.e2e3_evaluate as base
from exercise_recognition.s41d_metrics import SUP

warnings.filterwarnings("ignore")
OUT = P.P2_RESULTS / "pose_e2e3" / "v3"
CF = v2.CF / "r6of8"
KEY = [1, 2, 5, 6, 7, 8, 9, 10]


def gate_e3b(t, motion=True):
    out = []
    for r in t.itertuples():
        if r.n_reliable < 3 or r.share_reliable < 0.5:
            out.append("unknown"); continue
        el = [v for v in (getattr(r, "rng_inv_elbow_L"), getattr(r, "rng_inv_elbow_R")) if not np.isnan(v)]
        c = {"sq_hands": r.gate_share_upright_hands, "sq_knee": r.gate_knee_range,
             "b1": r.gate_share_horizontal, "b2": r.gate_share_wr_above_sh, "b3": max(el) if el else np.nan}
        av = {k: not np.isnan(v) for k, v in c.items()}
        sq = av["sq_hands"] and av["sq_knee"] and c["sq_hands"] >= 0.7 and c["sq_knee"] >= 25
        need = ["b1", "b2", "b3"] if motion else ["b1", "b2"]
        bn = all(av[k] for k in need) and c["b1"] >= 0.7 and c["b2"] >= 0.5 and (not motion or c["b3"] >= 20)
        used = ["sq_hands", "sq_knee"] + need
        if sq and bn: out.append("unknown")
        elif sq: out.append("back_squat")
        elif bn: out.append("flat_bench")
        elif all(av[k] for k in used): out.append("other")
        else: out.append("unknown")
    return out


def gate_stats(tab, gate_pred):
    g = tab[["video_or_clip", "label", "global_source", "fold"]].copy()
    g["gate"] = gate_pred
    g["pred"] = g.gate.where(g.gate.isin(SUP), "other"); g["routed"] = g.gate.isin(SUP); g["p_pred"] = 1.0
    s = base.route_stats(g); s["abstain_unknown"] = float((g.gate == "unknown").mean())
    b = g[g.label == "flat_bench"]
    s["bench_sources_routed"] = f"{b[b.gate == 'flat_bench'].global_source.nunique()}/{b.global_source.nunique()}"
    return s, g


def main():
    tabs = {n: pd.read_csv(CF / f"{n}.csv", encoding="utf-8-sig") for n in ["upright", "aug_r1", "aug_r3", "rot_assume_upright"]}
    O = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    ref = O[(O.backbone == "B0_imagenet") & (O.strategy == "orient_head") & (O.condition == "rotated")].set_index("clip")
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    z = np.load(P.P2_RESULTS / "pose_e1" / "pose_YOLO_pose.npz"); kp, det = z["kp"], z["det"]
    conf = np.where(det[..., None], np.nan_to_num(kp[:, :, KEY, 2]), 0).mean(-1)          # [N,3]
    usable = det & ((np.nan_to_num(kp[:, :, KEY, 2]) >= 0.5).sum(-1) >= 6)
    ABS = [0, 1, 3]

    # ---------------- O2 ----------------
    rows = []
    for clip, g in idx.groupby("video_or_clip"):
        ii = g.index.values
        mc, mu = conf[ii].mean(0), usable[ii].mean(0)
        pc = ABS[int(np.argmax(mc))]
        best_u = np.flatnonzero(mu == mu.max())
        pu = ABS[int(best_u[np.argmax(mc[best_u])])]
        rows.append(dict(clip=clip, label=g.label.iloc[0], true_rot=int(ref.rot[clip]),
                         pose_conf=pc, pose_usable=pu, b0_head_correct=bool(ref.rot[clip] == ref.rot_hat[clip])))
    E = pd.DataFrame(rows)
    E["pose_conf_correct"] = E.pose_conf == 0; E["pose_usable_correct"] = E.pose_usable == 0
    acc = {m: {"all": round(float(E[f"{m}_correct"].mean()), 3),
               **{f"true_rot_{r * 90}": round(float(E[E.true_rot == r][f"{m}_correct"].mean()), 3) for r in (0, 1, 3)}}
           for m in ("pose_conf", "pose_usable", "b0_head")}
    acc["note"] = "pose estimators choose among absolute {0,90,270}: accuracy independent of the simulated rotation by construction; b0_head is rotation-dependent"
    # downstream: classifier on image de-rotated by each estimator (E2 selected config)
    up = tabs["upright"].set_index("video_or_clip")
    abs_tab = {0: up, 1: tabs["aug_r1"].set_index("video_or_clip"), 3: tabs["aug_r3"].set_index("video_or_clip")}
    rot_obs = tabs["rot_assume_upright"].set_index("video_or_clip")
    down, derot_tables = {}, {}
    for m in ("pose_conf", "pose_usable", "b0_head"):
        te = up.copy()
        for r in E.itertuples():
            if m == "b0_head":
                if not r.b0_head_correct: te.loc[r.clip] = rot_obs.loc[r.clip, te.columns]
            else:
                k = getattr(r, m)
                if k != 0: te.loc[r.clip] = abs_tab[k].loc[r.clip, te.columns]
        te = te.reset_index(); derot_tables[m] = te
        d = base.crossfit(base.run_cv([tabs["upright"]], te, "temporal", "full", "logreg"))
        down[m] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base.route_stats(d).items()}
    safe_io.write_csv(E, OUT / "o2_orientation_per_clip.csv")
    safe_io.write_json(OUT / "o2_summary.json", {"accuracy": acc, "downstream_E2_selected": down})
    best_est = max(("pose_conf", "pose_usable", "b0_head"), key=lambda m: acc[m]["all"])

    # ---------------- E3b ----------------
    cl_all = pd.read_csv(v2.OUT / "r6of8" / "e2_oof_clips.csv", encoding="utf-8-sig")
    cl_up = cl_all[(cl_all.condition == "upright") & (cl_all.orientation == "full") &
                   (cl_all.features == "temporal") & (cl_all.classifier == "logreg")]
    d_rot = base.crossfit(base.run_cv([tabs["upright"]], derot_tables[best_est], "temporal", "full", "logreg"))
    res = []
    for cond, tab, cl in (("upright", tabs["upright"], cl_up), (f"rotated+derot({best_est})", derot_tables[best_est], d_rot)):
        for name, pred in (("E3 original gate", v2.gate_v2(tab)), ("E3b primary (b1&b2&b3)", gate_e3b(tab, True)),
                           ("E3b secondary (b1&b2)", gate_e3b(tab, False))):
            s, g = gate_stats(tab, pred)
            res.append(dict(condition=cond, method=name, **s))
            if name.startswith("E3b primary"):
                safe_io.write_csv(g, OUT / f"e3b_clips_{cond.split('+')[0]}.csv")
                gp = g
        s = base.route_stats(cl); res.append(dict(condition=cond, method="pose classifier alone", **s))
        m = cl.merge(gp[["video_or_clip", "gate"]], left_on="clip", right_on="video_or_clip")
        m["routed"] = m.routed & (m.pred == m.gate)
        res.append(dict(condition=cond, method="classifier AND E3b primary", **base.route_stats(m)))
    R = pd.DataFrame(res)
    u = R[R.condition == "upright"].set_index("method")
    accept = {"gate_alone": bool(u.loc["E3b primary (b1&b2&b3)", "frr_other_known"] <= 0.02 and
                                 u.loc["E3b primary (b1&b2&b3)", "route_bench"] >= 0.40 and
                                 u.loc["E3b primary (b1&b2&b3)", "squat_to_bench"] <= 0.05 and
                                 u.loc["E3b primary (b1&b2&b3)", "bench_to_squat"] <= 0.05),
              "classifier_AND_gate": bool(u.loc["classifier AND E3b primary", "frr_other_known"] <= 0.01 and
                                          u.loc["classifier AND E3b primary", "route_bench"] >= 0.35)}
    safe_io.write_csv(R, OUT / "e3b_summary.csv")
    safe_io.write_json(OUT / "e3b_acceptance.json", accept)
    ct = pd.crosstab(pd.read_csv(OUT / "e3b_clips_upright.csv").label, pd.read_csv(OUT / "e3b_clips_upright.csv").gate)
    safe_io.write_csv(ct.reset_index(), OUT / "e3b_crosstab_upright.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(json.dumps({"accuracy": acc, "downstream": down}, indent=1)); print("best estimator:", best_est)
    print(R.round(3).to_string()); print(accept); print(ct)


if __name__ == "__main__":
    main()
