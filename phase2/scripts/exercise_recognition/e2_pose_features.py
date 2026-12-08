"""
e2_pose_features.py — frame and clip pose features (protocol_E2_E3.json) for the E1-selected pipeline.
Library module + CLI that writes clip feature tables for every rotation / orientation variant.
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io

E1 = P.P2_RESULTS / "pose_e1"
OUT = P.P2_RESULTS / "pose_e2e3"
ROTS = [0, 1, 3]
NO, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R, HP_L, HP_R, KN_L, KN_R, AN_L, AN_R = range(13)
KEY = [SH_L, SH_R, WR_L, WR_R, HP_L, HP_R, KN_L, KN_R]


def unrotate(xy, k):
    """undo: apply k 90-deg CCW image turns to vectors: (dx,dy)->(dy,-dx)."""
    for _ in range(k % 4):
        xy = np.stack([xy[..., 1], -xy[..., 0]], -1)
    return xy


def ang(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def frame_features(kp, k_unrot):
    """kp [n,13,3] pixel coords in the observed image; k_unrot = CCW turns that bring it upright."""
    xy = unrotate(kp[..., :2] - kp[:, None, HP_L, :2], k_unrot)      # translation-free, gravity frame
    J = lambda i: xy[:, i]
    shm, hpm = (J(SH_L) + J(SH_R)) / 2, (J(HP_L) + J(HP_R)) / 2
    T = np.linalg.norm(shm - hpm, axis=-1) + 1e-6
    d = lambda a, b: np.linalg.norm(J(a) - J(b), axis=-1) / T
    ax = (hpm - shm) / T[:, None]                                     # unit torso axis shoulder->hip
    f = {}
    for s, (sh, el, wr, hp, kn, an) in {"L": (SH_L, EL_L, WR_L, HP_L, KN_L, AN_L),
                                         "R": (SH_R, EL_R, WR_R, HP_R, KN_R, AN_R)}.items():
        f[f"inv_elbow_{s}"] = ang(J(sh), J(el), J(wr)); f[f"inv_shoulder_{s}"] = ang(J(el), J(sh), J(hp))
        f[f"inv_hip_{s}"] = ang(J(sh), J(hp), J(kn)); f[f"inv_knee_{s}"] = ang(J(hp), J(kn), J(an))
        f[f"inv_wr_sh_{s}"] = d(wr, sh); f[f"inv_wr_hip_{s}"] = d(wr, hp); f[f"inv_an_hip_{s}"] = d(an, hp)
        rel = (J(wr) - shm) / T[:, None]
        along = (rel * ax).sum(-1); f[f"inv_wr_along_{s}"] = along
        f[f"inv_wr_perp_{s}"] = np.linalg.norm(rel - along[:, None] * ax, axis=-1)
    f["inv_wr_wr"] = d(WR_L, WR_R); f["inv_sh_w"] = d(SH_L, SH_R); f["inv_hip_w"] = d(HP_L, HP_R); f["inv_kn_w"] = d(KN_L, KN_R)
    up = shm - hpm                                                    # image y grows downward
    f["g_torso_from_vertical"] = np.degrees(np.arctan2(np.abs(up[:, 0]), -up[:, 1]))
    wrm, knm, anm = (J(WR_L) + J(WR_R)) / 2, (J(KN_L) + J(KN_R)) / 2, (J(AN_L) + J(AN_R)) / 2
    f["g_wr_above_sh"] = (shm[:, 1] - wrm[:, 1]) / T
    f["g_hip_above_kn"] = (knm[:, 1] - hpm[:, 1]) / T
    f["g_an_below_hip"] = (anm[:, 1] - hpm[:, 1]) / T
    f["g_nose_above_hip"] = (hpm[:, 1] - J(NO)[:, 1]) / T
    ext = np.nanmax(xy[..., :2], 1) - np.nanmin(xy[..., :2], 1)
    f["g_aspect"] = ext[:, 1] / (ext[:, 0] + 1e-6)
    return pd.DataFrame(f)


def clip_table(idx, kp, rel, rot_obs, k_unrot):
    """rot_obs: clip -> rotation index j into kp[:, j]; k_unrot: clip -> CCW turns to undo."""
    rows = []
    for clip, g in idx.groupby("video_or_clip"):
        ii = g.index.values; j = rot_obs[clip]
        ok = rel[ii, j]
        row = dict(video_or_clip=clip, label=g.label.iloc[0], global_source=g.global_source.iloc[0],
                   n_frames=len(ii), n_reliable=int(ok.sum()), share_reliable=float(ok.mean()))
        if ok.sum():
            F = frame_features(kp[ii[ok], j], k_unrot[clip])
            for c in F:
                v = F[c].values
                row[f"mean_{c}"] = np.nanmean(v)
                if ok.sum() >= 3:
                    p10, p90 = np.nanpercentile(v, [10, 90])
                    row[f"p10_{c}"], row[f"p90_{c}"], row[f"rng_{c}"], row[f"std_{c}"] = p10, p90, p90 - p10, np.nanstd(v)
                else:
                    row[f"p10_{c}"] = row[f"p90_{c}"] = row[f"mean_{c}"]; row[f"rng_{c}"] = row[f"std_{c}"] = 0.0
            # gate frame tests (protocol E3)
            tv, wsh = F.g_torso_from_vertical.values, F.g_wr_above_sh.values
            hands = (F.inv_wr_sh_L.values < 0.6) & (F.inv_wr_sh_R.values < 0.6)
            knee = np.nanmean(np.stack([F.inv_knee_L.values, F.inv_knee_R.values]), 0)
            row["gate_share_upright_hands"] = float(np.mean((tv < 45) & hands))
            row["gate_share_horizontal"] = float(np.mean(tv > 60))
            row["gate_share_wr_above_sh"] = float(np.mean(wsh > 0.3))
            row["gate_knee_range"] = float(np.nanpercentile(knee, 90) - np.nanpercentile(knee, 10)) if ok.sum() >= 3 else 0.0
            row["gate_knee_median"] = float(np.nanmedian(knee))
        rows.append(row)
    return pd.DataFrame(rows)


def load_pose(pipe):
    z = np.load(E1 / f"pose_{pipe}.npz")
    kp, det = z["kp"], z["det"]
    rel = det & (np.nan_to_num(kp[:, :, KEY, 2]) >= 0.5).all(-1)
    return kp, rel


def main():
    sel = json.loads((E1 / "e1_selection.json").read_text(encoding="utf-8"))
    pipe = sel["selected"]
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    O = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    ref = O[(O.backbone == "B0_imagenet") & (O.strategy == "orient_head") & (O.condition == "rotated")].set_index("clip")
    kp, rel = load_pose(pipe)
    clips = sorted(idx.video_or_clip.unique())
    jmap = {0: 0, 1: 1, 3: 2}
    r_true = {c: int(ref.rot[c]) for c in clips}
    r_hat = {c: int(ref.rot_hat[c]) for c in clips}
    variants = {
        "upright": ({c: 0 for c in clips}, {c: 0 for c in clips}),
        "rot_assume_upright": ({c: jmap[r_true[c]] for c in clips}, {c: 0 for c in clips}),
        "rot_cnn_orient": ({c: jmap[r_true[c]] for c in clips}, {c: (4 - r_hat[c]) % 4 for c in clips}),
        "rot_oracle": ({c: jmap[r_true[c]] for c in clips}, {c: (4 - r_true[c]) % 4 for c in clips}),
        "aug_r1": ({c: 1 for c in clips}, {c: 0 for c in clips}),
        "aug_r3": ({c: 2 for c in clips}, {c: 0 for c in clips}),
    }
    for name, (ro, ku) in variants.items():
        t = clip_table(idx, kp, rel, ro, ku)
        t["fold"] = t.video_or_clip.map(ref.fold).astype(int)
        safe_io.write_csv(t, OUT / "clip_features" / f"{name}.csv")
        print(name, t.shape, "uncertain clips:", int((t.n_reliable == 0).sum()), flush=True)
    safe_io.write_json(OUT / "clip_features" / "meta.json", {"pipeline": pipe,
        "rot_hat_accuracy_B0": float(np.mean([r_hat[c] == r_true[c] for c in clips]))})


if __name__ == "__main__":
    main()
