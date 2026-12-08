"""
rec_features.py — window-level pose features for exercise recognition (shared by training and
inference, so both use identical code).

Input : sequence of YOLOv8n-Pose keypoints of the tracked person, upright image, pixel coords,
        13 joints (nose, shoulders, elbows, wrists, hips, knees, ankles) x (x, y, conf).
Rules : amendment-v2 — frame usable if >= 6 of 8 key joints have conf >= 0.5; every feature needs
        its own joints reliable (NaN otherwise); rate-independent temporal summaries only.
Output: one dict per window (same columns as results/pose_e2e3/clip_features_v2/*.csv rows).
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from exercise_recognition.e2v2_pose_features import frame_features, share_cond, KEY, CONF

YOLO_IDS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]   # COCO-17 -> our 13-joint order


def usable_mask(kp):
    return (np.nan_to_num(kp[:, KEY, 2]) >= CONF).sum(-1) >= 6


def window_features(kp):
    """kp: [n,13,3] (NaN rows allowed for 'no person'); returns feature dict (exact clip_table logic)."""
    kp = np.asarray(kp, np.float32)
    det = ~np.isnan(kp[:, 0, 2]) if len(kp) else np.zeros(0, bool)
    ok = det & usable_mask(np.nan_to_num(kp, nan=0.0)) if len(kp) else det
    row = dict(n_frames=len(kp), n_reliable=int(ok.sum()), share_reliable=float(ok.mean()) if len(kp) else 0.0)
    if ok.sum():
        F, G = frame_features(kp[ok], 0)
        for c in F:
            v = F[c].values; a = ~np.isnan(v)
            row[f"miss_{c}"] = float(1 - a.mean())
            row[f"mean_{c}"] = float(np.nanmean(v)) if a.any() else np.nan
            if a.sum() >= 3:
                p10, p90 = np.nanpercentile(v, [10, 90])
                row[f"p10_{c}"], row[f"p90_{c}"], row[f"rng_{c}"], row[f"std_{c}"] = p10, p90, p90 - p10, float(np.nanstd(v))
            else:
                row[f"p10_{c}"] = row[f"p90_{c}"] = row[f"rng_{c}"] = row[f"std_{c}"] = np.nan
        n = int(ok.sum())
        row["gate_share_upright_hands"] = share_cond(G.t_upright_hands.values, n)
        row["gate_share_horizontal"] = share_cond(G.t_horizontal.values, n)
        row["gate_share_wr_above_sh"] = share_cond(G.t_wr_above_sh.values, n)
        kn = G.knee.values; ka = ~np.isnan(kn)
        row["gate_knee_range"] = float(np.nanpercentile(kn, 90) - np.nanpercentile(kn, 10)) if ka.sum() >= 3 else np.nan
        row["gate_knee_median"] = float(np.nanmedian(kn)) if ka.sum() >= 3 else np.nan
    return row


def yolo_to13(kd):
    """YOLOv8-pose keypoints [17,3] -> [13,3]."""
    return np.asarray(kd, np.float32)[YOLO_IDS]
