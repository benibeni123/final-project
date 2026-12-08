"""
r3_dev_router_eval.py — development evaluation of the ACTUAL router decision logic (usable-frame
windows of 9, step 3, span <= 30 samples, whole-clip fallback, majority >= 60% over decisive windows)
with out-of-fold recognizers (same recipe as the frozen model: 15-class LogReg + sub-window
augmentation, tau 0, no vetoes; trained on the other 4 source-grouped folds). Video = Kaggle clip.
Also the same metrics under simulated rotation with image de-rotation by the pose-usable estimator
(the documented no-metadata fallback). Output -> results/recognition/r3_*.csv/json
"""
import json, sys, time, warnings
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io
from recognition.rec_features import window_features, usable_mask
from recognition.r1_train_recognizer import build_tables, feature_cols, fit, route_probs, decide, ROUTE
from integration.exercise_router import WIN, STEP, MAX_SPAN, video_decision

warnings.filterwarnings("ignore")
OUT = P.P2_RESULTS / "recognition"


def clip_decision(kseq, m, med, cols):
    usable = [i for i, k in enumerate(kseq) if not np.isnan(k[0, 2]) and usable_mask(np.nan_to_num(k)[None])[0]]
    seqs = []
    for s in range(0, max(0, len(usable) - WIN + 1), STEP):
        ids = usable[s:s + WIN]
        if ids[-1] - ids[0] <= MAX_SPAN: seqs.append(ids)
    if len(seqs) < 2 and len(usable) >= 3: seqs = [usable, usable]
    labs = []
    for ids in seqs:
        t = pd.DataFrame([window_features(np.stack([kseq[i] for i in ids]))])
        for c in cols:
            if c not in t: t[c] = np.nan
        ps, pb = route_probs(m, med, t, cols)
        labs.append(decide(ps, pb, t, 0.0, [])[0])
    return video_decision(labs)


def metrics(df):
    true = df.label.map(lambda l: ROUTE.get(l, "OTHER")).values; pred = df.pred.values
    sq, bn, ot = true == "SQUAT", true == "BENCH", true == "OTHER"
    return {"squat_recall": float((pred[sq] == "SQUAT").mean()), "bench_recall": float((pred[bn] == "BENCH").mean()),
            "squat_to_bench": float((pred[sq] == "BENCH").mean()), "bench_to_squat": float((pred[bn] == "SQUAT").mean()),
            "other_false_routing": float(np.isin(pred[ot], ["SQUAT", "BENCH"]).mean()),
            "unknown_rate": float((pred == "UNKNOWN").mean()),
            "unknown_rate_squat": float((pred[sq] == "UNKNOWN").mean()), "unknown_rate_bench": float((pred[bn] == "UNKNOWN").mean()),
            "accuracy_3way_unknown_as_other": float(np.mean(np.where(np.isin(pred, ["OTHER", "UNKNOWN"]), "OTHER", pred) == true)),
            "squat_sources": f"{df[sq & (pred == 'SQUAT')].source.nunique()}/{df[sq].source.nunique()}",
            "bench_sources": f"{df[bn & (pred == 'BENCH')].source.nunique()}/{df[bn].source.nunique()}",
            "n": {"squat": int(sq.sum()), "bench": int(bn.sum()), "other": int(ot.sum())}}


def main():
    full, sub, _ = build_tables()
    cols = feature_cols(full)
    for c in cols:
        if c not in sub: sub[c] = np.nan
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    z = np.load(P.P2_RESULTS / "pose_e1" / "pose_YOLO_pose.npz"); kp, det = z["kp"], z["det"]
    kp = np.where(det[..., None, None], kp, np.nan)                 # [N,3 rots,13,3]
    ABS = [0, 1, 3]
    rows = []
    for k in sorted(full.fold.unique()):
        tr = pd.concat([full[full.fold != k], sub[sub.fold != k]])
        m, med = fit(tr[tr.n_reliable > 0], cols, False)
        for r in full[full.fold == k].itertuples():
            g = idx[idx.video_or_clip == r.clip].sort_values("frame_no"); ii = g.index.values
            t0 = time.perf_counter()
            pred, share = clip_decision(list(kp[ii, 0]), m, med, cols)
            dt = time.perf_counter() - t0
            # no-metadata fallback: pick absolute rotation with most usable frames (as the router does)
            us = [usable_mask(np.nan_to_num(kp[ii, j])).sum() for j in range(3)]
            j = int(np.argmax(us))
            pred_fb, _ = clip_decision(list(kp[ii, j]), m, med, cols)
            rows.append(dict(clip=r.clip, label=r.label, source=r.source, fold=k, pred=pred, agreement=share,
                             pred_no_metadata_fallback=pred_fb, fallback_chose_upright=ABS[j] == 0, decision_ms=dt * 1000))
    D = pd.DataFrame(rows)
    safe_io.write_csv(D, OUT / "r3_dev_router_clips.csv")
    res = {"upright_or_metadata": metrics(D), "no_metadata_pose_fallback": metrics(D.assign(pred=D.pred_no_metadata_fallback)),
           "fallback_orientation_accuracy": float(D.fallback_chose_upright.mean()),
           "decision_ms_median": float(D.decision_ms.median())}
    safe_io.write_json(OUT / "r3_dev_router_metrics.json", res)
    print(json.dumps(res, indent=1))
    print(pd.crosstab(D.label.map(lambda l: ROUTE.get(l, "OTHER")), D.pred))


if __name__ == "__main__":
    main()
