"""
r1_train_recognizer.py — 3-way exercise recognizer (SQUAT / BENCH / OTHER, + UNKNOWN) from pose.

Development pool only (Kaggle train+val roles; same 5 source-grouped folds as Stage 4.1).
Candidates (identical features: amendment-v2 temporal pose summaries):
  C1 15-class LogReg -> route probs        C2 3-class LogReg
  C3 = C1 + sub-window augmentation        C4 = C2 + sub-window augmentation
Veto rules on top of the best candidate (pose 'bar position' / posture contradictions):
  V_bar   : SQUAT -> OTHER if hands-at-shoulders share is available and < 0.3
  V_horiz : SQUAT -> OTHER if horizontal-torso share is available and >= 0.7
  V_sq_in_bench : BENCH -> OTHER if squat evidence (hands-at-shoulders >= 0.7 and knee range >= 25)
UNKNOWN if < 3 usable frames. Routing threshold tau cross-fitted (other folds) for <= 5% false routing
of other-known clips. Selection: tau-constrained, highest mean(squat, bench) routing recall; ties ->
fewer components. Evaluated on full clips AND on 9-sample windows (inference-like); the 5% false-
routing limit must hold on BOTH (added after the first run showed C2 at 5.6% on windows — dev data only).
Final model refit on the whole development pool -> models/exercise_recognition/recognizer_v1.pkl
"""
import hashlib, json, pickle, sys, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import paths as P, safe_io
from recognition.rec_features import window_features

warnings.filterwarnings("ignore")
OUT = P.P2_RESULTS / "recognition"
MOD = P.P2_MODELS / "exercise_recognition"
SEED = 42
GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
ROUTE = {"back_squat": "SQUAT", "flat_bench": "BENCH"}


def feature_cols(t):
    return [c for c in t.columns if c.startswith(("mean_", "miss_", "p10_", "p90_", "rng_", "std_"))]


def build_tables():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    folds = pd.read_csv(P.P2_RESULTS / "pose_e2e3" / "clip_features_v2" / "r6of8" / "upright.csv",
                        encoding="utf-8-sig").set_index("video_or_clip").fold
    z = np.load(P.P2_RESULTS / "pose_e1" / "pose_YOLO_pose.npz"); kp, det = z["kp"][:, 0], z["det"][:, 0]
    kp = np.where(det[:, None, None], kp, np.nan)
    rng = np.random.default_rng(SEED)
    full, sub, win9 = [], [], []
    for clip, g in idx.sort_values("frame_no").groupby("video_or_clip"):
        ii = g.index.values; meta = dict(clip=clip, label=g.label.iloc[0], source=g.global_source.iloc[0], fold=int(folds[clip]))
        full.append({**meta, **window_features(kp[ii])})
        for L in (6, 9, 12):                                     # augmentation windows
            if len(ii) > L:
                for s in rng.choice(len(ii) - L + 1, min(2, len(ii) - L + 1), replace=False):
                    sub.append({**meta, **window_features(kp[ii[s:s + L]])})
        if len(ii) >= 9:                                         # inference-like evaluation windows
            for s in range(0, len(ii) - 8, 9):
                win9.append({**meta, "win": s, **window_features(kp[ii[s:s + 9]])})
    return pd.DataFrame(full), pd.DataFrame(sub), pd.DataFrame(win9)


def fit(train, cols, three_way):
    y = train.label.map(lambda l: ROUTE.get(l, "OTHER")) if three_way else train.label
    med = train[cols].median()
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    m.fit(train[cols].fillna(med).fillna(0).values, y.values)
    return m, med


def route_probs(m, med, te, cols):
    p = m.predict_proba(te[cols].fillna(med).fillna(0).values)
    cl = list(m.classes_)
    ps = p[:, cl.index("back_squat")] if "back_squat" in cl else p[:, cl.index("SQUAT")]
    pb = p[:, cl.index("flat_bench")] if "flat_bench" in cl else p[:, cl.index("BENCH")]
    return ps, pb


def decide(ps, pb, tab, tau, vetoes):
    out = []
    for s, b, r in zip(ps, pb, tab.itertuples()):
        if r.n_reliable < 3: out.append("UNKNOWN"); continue
        po = 1 - s - b
        cls = "SQUAT" if s >= max(b, po) else "BENCH" if b >= max(s, po) else "OTHER"
        p = s if cls == "SQUAT" else b if cls == "BENCH" else po
        if cls in ("SQUAT", "BENCH") and p < tau: cls = "OTHER"
        uh, hz, kr = r.gate_share_upright_hands, r.gate_share_horizontal, r.gate_knee_range
        if cls == "SQUAT" and "V_bar" in vetoes and not np.isnan(uh) and uh < 0.3: cls = "OTHER"
        if cls == "SQUAT" and "V_horiz" in vetoes and not np.isnan(hz) and hz >= 0.7: cls = "OTHER"
        if cls == "BENCH" and "V_sq_in_bench" in vetoes and not np.isnan(uh) and not np.isnan(kr) and uh >= 0.7 and kr >= 25:
            cls = "OTHER"
        out.append(cls)
    return np.array(out)


def stats(tab, pred):
    true = tab.label.map(lambda l: ROUTE.get(l, "OTHER")).values
    sq, bn, ot = true == "SQUAT", true == "BENCH", true == "OTHER"
    routed = np.isin(pred, ["SQUAT", "BENCH"])
    acc3 = np.mean(np.where(np.isin(pred, ["OTHER", "UNKNOWN"]), "OTHER", pred) == true)
    return {"squat_recall": float((pred[sq] == "SQUAT").mean()), "bench_recall": float((pred[bn] == "BENCH").mean()),
            "squat_to_bench": float((pred[sq] == "BENCH").mean()), "bench_to_squat": float((pred[bn] == "SQUAT").mean()),
            "other_false_routing": float(routed[ot].mean()), "unknown_rate": float((pred == "UNKNOWN").mean()),
            "accuracy_3way": float(acc3), "n_squat": int(sq.sum()), "n_bench": int(bn.sum()), "n_other": int(ot.sum()),
            "squat_sources_routed": f"{tab[sq & (pred == 'SQUAT')].source.nunique()}/{tab[sq].source.nunique()}",
            "bench_sources_routed": f"{tab[bn & (pred == 'BENCH')].source.nunique()}/{tab[bn].source.nunique()}"}


def cv(full, sub, win9, cols, three_way, aug):
    """returns OOF route probs for full clips and 9-windows."""
    res = {}
    for name, te_all in (("full", full), ("win9", win9)):
        ps = np.zeros(len(te_all)); pb = np.zeros(len(te_all))
        for k in sorted(full.fold.unique()):
            tr = full[full.fold != k]
            if aug: tr = pd.concat([tr, sub[sub.fold != k]])
            m, med = fit(tr[tr.n_reliable > 0], cols, three_way)
            msk = (te_all.fold == k).values
            ps[msk], pb[msk] = route_probs(m, med, te_all[msk], cols)
        res[name] = (ps, pb)
    return res


def crossfit_tau(tab, ps, pb, vetoes):
    tau = np.zeros(len(tab))
    for k in tab.fold.unique():
        o = (tab.fold != k).values
        true_o = tab[o].label.map(lambda l: ROUTE.get(l, "OTHER")).values == "OTHER"
        t_k = 1.01
        for t in GRID:
            pr = decide(ps[o], pb[o], tab[o], t, vetoes)
            if np.isin(pr[true_o], ["SQUAT", "BENCH"]).mean() <= 0.05: t_k = t; break
        tau[(tab.fold == k).values] = t_k
    pred = np.array([decide(ps[i:i + 1], pb[i:i + 1], tab.iloc[i:i + 1], tau[i], vetoes)[0] for i in range(len(tab))])
    return pred, tau


def main():
    full, sub, win9 = build_tables()
    cols = feature_cols(full)
    for t in (sub, win9):
        for c in cols:
            if c not in t: t[c] = np.nan
    safe_io.write_csv(full, OUT / "r1_full_clip_features.csv")
    rows, oof = [], {}
    cands = {"C1_15class": (False, False), "C2_3class": (True, False), "C3_15class_aug": (False, True), "C4_3class_aug": (True, True)}
    for name, (three, aug) in cands.items():
        r = cv(full, sub, win9, cols, three, aug); oof[name] = r
        for vset in ([], ["V_bar"], ["V_bar", "V_horiz", "V_sq_in_bench"]):
            for ev, tab in (("full", full), ("win9", win9)):
                ps, pb = r[ev]
                pred, tau = crossfit_tau(tab, ps, pb, vset)
                rows.append(dict(candidate=name, vetoes="+".join(vset) or "none", eval=ev, tau_mean=float(tau.mean()),
                                 **stats(tab, pred)))
        print(name, "done", flush=True)
    R = pd.DataFrame(rows)
    safe_io.write_csv(R, OUT / "r1_candidates.csv")
    f = R[R["eval"] == "full"].copy()
    f["route_mean"] = (f.squat_recall + f.bench_recall) / 2
    f["complexity"] = f.candidate.str.contains("aug").astype(int) + f.vetoes.str.count(r"V_")
    # safety must hold at the inference unit too: <= 5% false routing on full clips AND on 9-sample windows
    w = R[R["eval"] == "win9"].set_index(["candidate", "vetoes"]).other_false_routing
    f["frr_win9"] = [w[(c, v)] for c, v in zip(f.candidate, f.vetoes)]
    ok = f[(f.other_false_routing <= 0.05) & (f.frr_win9 <= 0.05)]
    best = (ok if len(ok) else f).sort_values(["route_mean", "complexity"], ascending=[False, True]).iloc[0]
    # ---- refit final model on the whole development pool ----
    three, aug = cands[best.candidate]
    vset = [] if best.vetoes == "none" else best.vetoes.split("+")
    tr = pd.concat([full, sub]) if aug else full
    m, med = fit(tr[tr.n_reliable > 0], cols, three)
    ps, pb = oof[best.candidate]["full"]
    tau_final = 1.01
    true_o = full.label.map(lambda l: ROUTE.get(l, "OTHER")).values == "OTHER"
    for t in GRID:
        if np.isin(decide(ps, pb, full, t, vset)[true_o], ["SQUAT", "BENCH"]).mean() <= 0.05: tau_final = float(t); break
    blob = {"model": m, "medians": med.to_dict(), "cols": cols, "tau": tau_final, "vetoes": vset,
            "candidate": best.candidate, "classes": list(m.classes_), "min_usable_frames": 3,
            "sampling_note": "trained on Kaggle frames sampled every 10th raw frame (fps unknown); inference samples ~3 Hz"}
    raw = pickle.dumps(blob)
    safe_io.write_bytes(MOD / "recognizer_v1.pkl", raw)
    meta = {k: v for k, v in blob.items() if k not in ("model", "medians")}
    meta.update(sha256=hashlib.sha256(raw).hexdigest().upper(), selected=best.to_dict(),
                trained_on="Kaggle development pool (manifest roles train+val), 342 clips, 91 global sources")
    safe_io.write_json(MOD / "recognizer_v1.json", meta)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(R.round(3).to_string()); print("SELECTED:", best.candidate, best.vetoes, "tau_final", tau_final)


if __name__ == "__main__":
    main()
