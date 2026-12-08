"""
r0_parity_test.py — verifies that rec_features.window_features (used at inference) reproduces the
E2 clip features (clip_features_v2/r6of8/upright.csv) exactly on all development clips.
Output -> results/recognition/r0_parity.json
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io
from recognition.rec_features import window_features


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    ref = pd.read_csv(P.P2_RESULTS / "pose_e2e3" / "clip_features_v2" / "r6of8" / "upright.csv", encoding="utf-8-sig").set_index("video_or_clip")
    z = np.load(P.P2_RESULTS / "pose_e1" / "pose_YOLO_pose.npz"); kp, det = z["kp"][:, 0], z["det"][:, 0]
    kp = np.where(det[:, None, None], kp, np.nan)
    cols = [c for c in ref.columns if c not in ("video_or_clip", "label", "global_source", "fold")]
    maxdiff, nan_mismatch = 0.0, 0
    for clip, g in idx.groupby("video_or_clip"):
        row = window_features(kp[g.index.values])
        for c in cols:
            a, b = ref.at[clip, c], row.get(c, np.nan)
            if np.isnan(a) != np.isnan(b): nan_mismatch += 1
            elif not np.isnan(a): maxdiff = max(maxdiff, abs(a - b))
    res = {"clips": int(idx.video_or_clip.nunique()), "columns": len(cols), "max_abs_diff": maxdiff,
           "nan_pattern_mismatches": nan_mismatch, "PASS": bool(maxdiff < 1e-6 and nan_mismatch == 0)}
    safe_io.write_json(P.P2_RESULTS / "recognition" / "r0_parity.json", res)
    print(res)


if __name__ == "__main__":
    main()
