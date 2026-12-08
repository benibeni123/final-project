"""
e2v2_pose_features.py — clip pose features under protocol_amendment_v2.json:
per-joint reliability, per-feature required joints (NaN if any is unreliable), torso reference from
any reliable shoulder/hip, missingness indicators, three-valued E3 gate conditions.
Writes clip tables for frame criterion 'r6of8' (amended) and 'r8of8' (original, comparison).
Output -> results/pose_e2e3/clip_features_v2/<criterion>/<variant>.csv
"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from common import paths as P, safe_io
from exercise_recognition.e2_pose_features import unrotate

E1 = P.P2_RESULTS / "pose_e1"
OUT = P.P2_RESULTS / "pose_e2e3" / "clip_features_v2"
NO, SH_L, SH_R, EL_L, EL_R, WR_L, WR_R, HP_L, HP_R, KN_L, KN_R, AN_L, AN_R = range(13)
KEY = [SH_L, SH_R, WR_L, WR_R, HP_L, HP_R, KN_L, KN_R]
CONF = 0.5


def ang(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def mean_of(xy, ok, ids):
    """mean of the reliable joints in ids (NaN where none reliable)."""
    m = ok[:, ids].astype(float)
    s = (xy[:, ids] * m[..., None]).sum(1)
    n = m.sum(1)
    out = s / np.where(n > 0, n, np.nan)[:, None]
    return out


def frame_features(kp, k_unrot):
    """kp [n,13,3]; returns DataFrame of features (NaN when required joints unreliable) + gate tests (NaN = unavailable)."""
    ok = np.nan_to_num(kp[..., 2]) >= CONF
    xy = unrotate(kp[..., :2], k_unrot)
    xy = np.where(ok[..., None], xy, np.nan)                       # unreliable coordinates are never used
    J = lambda i: xy[:, i]
    shm, hpm = mean_of(xy, ok, [SH_L, SH_R]), mean_of(xy, ok, [HP_L, HP_R])
    T = np.linalg.norm(shm - hpm, axis=-1)                          # NaN if no reliable shoulder or hip
    T = np.where(T > 1e-6, T, np.nan)
    ax = (hpm - shm) / T[:, None]
    d = lambda a, b: np.linalg.norm(J(a) - J(b), axis=-1) / T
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
    up = shm - hpm
    f["g_torso_from_vertical"] = np.degrees(np.arctan2(np.abs(up[:, 0]), -up[:, 1]))
    wrm, knm, anm = mean_of(xy, ok, [WR_L, WR_R]), mean_of(xy, ok, [KN_L, KN_R]), mean_of(xy, ok, [AN_L, AN_R])
    f["g_wr_above_sh"] = (shm[:, 1] - wrm[:, 1]) / T
    f["g_hip_above_kn"] = (knm[:, 1] - hpm[:, 1]) / T
    f["g_an_below_hip"] = (anm[:, 1] - hpm[:, 1]) / T
    f["g_nose_above_hip"] = (hpm[:, 1] - J(NO)[:, 1]) / T
    ext = np.nanmax(xy, 1) - np.nanmin(xy, 1)
    f["g_aspect"] = np.where(ok.sum(1) >= 6, ext[:, 1] / (ext[:, 0] + 1e-6), np.nan)
    F = pd.DataFrame(f)
    # ---- three-valued gate tests (NaN = unavailable) ----
    tv = F.g_torso_from_vertical.values
    hands_ok = ~np.isnan(F.inv_wr_sh_L.values) & ~np.isnan(F.inv_wr_sh_R.values)
    hands = np.where(hands_ok, (F.inv_wr_sh_L.values < 0.6) & (F.inv_wr_sh_R.values < 0.6), np.nan)
    G = pd.DataFrame({
        "t_upright_hands": np.where(np.isnan(tv) | np.isnan(hands), np.nan, (tv < 45) & (hands == 1)),
        "t_horizontal": np.where(np.isnan(tv), np.nan, tv > 60),
        "t_wr_above_sh": np.where(np.isnan(F.g_wr_above_sh.values), np.nan, F.g_wr_above_sh.values > 0.3),
        "knee": np.nanmean(np.stack([F.inv_knee_L.values, F.inv_knee_R.values]), 0)})
    return F, G


def share_cond(v, n_usable):
    a = ~np.isnan(v)
    if a.sum() >= 3 and a.sum() >= 0.5 * n_usable:
        return float(np.nanmean(v))
    return np.nan


def clip_table(idx, kp, usable, rot_obs, k_unrot):
    rows = []
    for clip, g in idx.groupby("video_or_clip"):
        ii = g.index.values; j = rot_obs[clip]; ok = usable[ii, j]
        row = dict(video_or_clip=clip, label=g.label.iloc[0], global_source=g.global_source.iloc[0],
                   n_frames=len(ii), n_reliable=int(ok.sum()), share_reliable=float(ok.mean()))
        if ok.sum():
            F, G = frame_features(kp[ii[ok], j], k_unrot[clip])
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
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    idx = pd.read_csv(P.P2_RESULTS / "stage4_1" / "features" / "dev_index.csv", encoding="utf-8-sig")
    O = pd.read_csv(P.P2_RESULTS / "stage4_1" / "oof_clips.csv", encoding="utf-8-sig")
    ref = O[(O.backbone == "B0_imagenet") & (O.strategy == "orient_head") & (O.condition == "rotated")].set_index("clip")
    z = np.load(E1 / "pose_YOLO_pose.npz"); kp, det = z["kp"], z["det"]
    nkey = (np.nan_to_num(kp[:, :, KEY, 2]) >= CONF).sum(-1)
    clips = sorted(idx.video_or_clip.unique()); jmap = {0: 0, 1: 1, 3: 2}
    r_true = {c: int(ref.rot[c]) for c in clips}; r_hat = {c: int(ref.rot_hat[c]) for c in clips}
    variants = {
        "upright": ({c: 0 for c in clips}, {c: 0 for c in clips}),
        "rot_assume_upright": ({c: jmap[r_true[c]] for c in clips}, {c: 0 for c in clips}),
        "rot_cnn_orient": ({c: jmap[r_true[c]] for c in clips}, {c: (4 - r_hat[c]) % 4 for c in clips}),
        "rot_oracle": ({c: jmap[r_true[c]] for c in clips}, {c: (4 - r_true[c]) % 4 for c in clips}),
        "aug_r1": ({c: 1 for c in clips}, {c: 0 for c in clips}),
        "aug_r3": ({c: 2 for c in clips}, {c: 0 for c in clips}),
    }
    for crit, usable in (("r6of8", det & (nkey >= 6)), ("r8of8", det & (nkey >= 8))):
        for name, (ro, ku) in variants.items():
            t = clip_table(idx, kp, usable, ro, ku)
            t["fold"] = t.video_or_clip.map(ref.fold).astype(int)
            safe_io.write_csv(t, OUT / crit / f"{name}.csv")
            print(crit, name, t.shape, "uncertain clips:", int((t.n_reliable == 0).sum()), flush=True)
    safe_io.write_json(OUT / "meta.json", {"pipeline": "YOLO_pose", "rot_hat_accuracy_B0":
                                            float(np.mean([r_hat[c] == r_true[c] for c in clips]))})


if __name__ == "__main__":
    main()
