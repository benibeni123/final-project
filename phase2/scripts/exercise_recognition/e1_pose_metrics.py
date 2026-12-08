"""
e1_pose_metrics.py — E1 metrics + pre-registered pipeline selection (protocol_E1.json).
Output -> results/pose_e1/e1_*.csv, e1_selection.json
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

OUT = P.P2_RESULTS / "pose_e1"
PIPES = ["MP_full", "YOLO_pose", "YOLOdet_MP_crop"]
ROTS = [0, 1, 3]
KEY = [1, 2, 5, 6, 7, 8, 9, 10]          # shoulders, wrists, hips, knees in the 13-joint order


def torso(kp):  # mean shoulder->hip length, kp [...,13,3]
    sh = (kp[..., 1, :2] + kp[..., 2, :2]) / 2; hp = (kp[..., 7, :2] + kp[..., 8, :2]) / 2
    return np.linalg.norm(sh - hp, axis=-1)


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    idx["frame_no"] = idx.frame_no.astype(int)
    D = {p: dict(np.load(OUT / f"pose_{p}.npz")) for p in PIPES}
    rows, cls_rows, src_rows = [], [], []
    for p in PIPES:
        kp, det = D[p]["kp"], D[p]["det"]
        reliable = det & (np.nan_to_num(kp[:, :, KEY, 2]) >= 0.5).all(-1)
        for j, r in enumerate(ROTS):
            f = idx.assign(det=det[:, j], rel=reliable[:, j], t=torso(kp[:, j]))
            clip = f.groupby("video_or_clip").agg(label=("label", "first"), src=("global_source", "first"),
                                                  rel=("rel", "mean"), det=("det", "mean"))
            clip["covered"] = clip.rel >= 0.5
            # stability: consecutive detected frames with < 30% torso change
            st = []
            for _, g in f.sort_values("frame_no").groupby("video_or_clip"):
                t = g.t.values[g.det.values]
                if len(t) > 1: st.append(np.mean(np.abs(np.diff(t)) / np.maximum(t[:-1], 1e-6) < 0.3))
            rows.append(dict(pipeline=p, rot=r * 90, frame_det=f.det.mean(), frame_reliable=f.rel.mean(),
                             clip_coverage=clip.covered.mean(), stability=np.mean(st),
                             ms_median=float(np.median(D[p]["ms"][:, j]))))
            for lab, g in clip.groupby("label"):
                s = g.groupby("src").covered.mean()
                cls_rows.append(dict(pipeline=p, rot=r * 90, label=lab, clips=len(g), clip_coverage=g.covered.mean(),
                                     frame_reliable=f[f.label == lab].rel.mean(), sources=len(s),
                                     worst_source_coverage=s.min()))
            if r == 0:
                for s, g in clip.groupby("src"):
                    src_rows.append(dict(pipeline=p, source=s, label=";".join(sorted(g.label.unique())),
                                         clips=len(g), clip_coverage=g.covered.mean()))
    T = pd.DataFrame(rows); C = pd.DataFrame(cls_rows); S = pd.DataFrame(src_rows)
    # agreement MP_full vs YOLO_pose (r=0), key joints, normalised by torso length
    a, b = D["MP_full"], D["YOLO_pose"]
    both = a["det"][:, 0] & b["det"][:, 0]
    d = np.linalg.norm(a["kp"][both, 0][:, KEY, :2] - b["kp"][both, 0][:, KEY, :2], axis=-1)
    agree = np.nanmedian(d / torso(a["kp"][both, 0])[:, None], axis=0)
    safe_io.write_csv(T, OUT / "e1_overall.csv"); safe_io.write_csv(C, OUT / "e1_per_class.csv")
    safe_io.write_csv(S, OUT / "e1_per_source_r0.csv")
    # selection
    sb = C[C.label.isin(["back_squat", "flat_bench"])]
    score = sb.groupby("pipeline").clip_coverage.mean()
    worst = sb.groupby("pipeline").worst_source_coverage.mean()
    lat = T.groupby("pipeline").ms_median.median()
    best = score.idxmax()
    close = score[score >= score.max() - 0.03].index.tolist()
    if len(close) > 1:
        best = sorted(close, key=lambda q: (-round(worst[q], 2), lat[q]))[0]
    r0 = C[(C.rot == 0) & (C.pipeline == best) & C.label.isin(["back_squat", "flat_bench"])]
    feasible = bool((r0.clip_coverage >= 0.7).all())
    sel = {"score_squat_bench_mean_cov": score.round(4).to_dict(), "worst_source_mean": worst.round(4).to_dict(),
           "latency_ms": lat.round(1).to_dict(), "selected": best, "close_candidates": close,
           "feasibility_r0_squat_bench_cov": r0.set_index("label").clip_coverage.round(3).to_dict(),
           "feasible": feasible, "agreement_MP_vs_YOLO_norm_by_torso_r0": dict(zip(
               ["sh_L", "sh_R", "wr_L", "wr_R", "hip_L", "hip_R", "kn_L", "kn_R"], np.round(agree, 3).tolist())),
           "frames_both_detected_r0": int(both.sum())}
    safe_io.write_json(OUT / "e1_selection.json", sel)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string())
    print(C[C.label.isin(["back_squat", "flat_bench"])].round(3).to_string())
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
