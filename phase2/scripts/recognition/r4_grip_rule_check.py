"""
r4_grip_rule_check.py — candidate safety rule motivated by the demo finding (bodyweight squat with
crossed arms produced SQUAT windows) and by the known pose blind spot (no barbell visibility):
  grip ratio = |wrist_L - wrist_R| / |shoulder_L - shoulder_R| (frames with all 4 joints reliable),
  median per clip. A-priori biomechanics: barbell back squat / bench grips are wider than the
  shoulders; crossed arms / goblet / prayer hands are narrower. Candidate thresholds 1.0 / 1.2.
Development clips only: reports the RECALL COST on true squat/bench and the availability of the ratio.
The demo clip is reported but is no longer an independent check.
Output -> results/recognition/r4_grip_rule.json
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

SH_L, SH_R, WR_L, WR_R = 1, 2, 5, 6


def grip_ratio(kp):
    c = np.nan_to_num(kp[:, [SH_L, SH_R, WR_L, WR_R], 2]) >= 0.5
    ok = c.all(1)
    if ok.sum() < 3: return np.nan, int(ok.sum())
    w = np.linalg.norm(kp[ok, WR_L, :2] - kp[ok, WR_R, :2], axis=1)
    s = np.linalg.norm(kp[ok, SH_L, :2] - kp[ok, SH_R, :2], axis=1)
    return float(np.median(w / np.maximum(s, 1e-6))), int(ok.sum())


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    z = np.load(P.P2_RESULTS / "pose_e1" / "pose_YOLO_pose.npz"); kp = np.where(z["det"][:, 0, None, None], z["kp"][:, 0], np.nan)
    D = pd.read_csv(P.P2_RESULTS / "recognition" / "r3_dev_router_clips.csv", encoding="utf-8-sig")
    rows = []
    for clip, g in idx.groupby("video_or_clip"):
        r, n = grip_ratio(kp[g.index.values]); rows.append(dict(clip=clip, label=g.label.iloc[0], grip_ratio=r, n_frames_4joints=n))
    G = pd.DataFrame(rows).merge(D[["clip", "pred"]], on="clip")
    out = {}
    for lab in ("back_squat", "flat_bench"):
        g = G[G.label == lab]; routed = g[g.pred == ("SQUAT" if lab == "back_squat" else "BENCH")]
        out[lab] = {"clips": len(g), "ratio_available": int(g.grip_ratio.notna().sum()),
                    "ratio_quantiles": g.grip_ratio.quantile([.1, .25, .5, .75, .9]).round(2).to_dict(),
                    "routed_clips": len(routed),
                    **{f"routed_lost_if_veto_lt_{t}": int((routed.grip_ratio < t).sum()) for t in (1.0, 1.2)},
                    "routed_lost_if_unavailable_blocks": int(routed.grip_ratio.isna().sum())}
    o = G[~G.label.isin(["back_squat", "flat_bench"]) & G.pred.isin(["SQUAT", "BENCH"])]
    out["false_routed_other_clips"] = o[["clip", "label", "pred", "grip_ratio"]].to_dict("records")
    d = json.load(open(P.P2_RESULTS / "demo" / "demo_squat_set1_summary.json", encoding="utf-8"))
    safe_io.write_json(P.P2_RESULTS / "recognition" / "r4_grip_rule.json", out)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
