"""
a8_train_serve_skew.py — measure (not fix) train/serve preprocessing differences on a sample.

Training pose features (CSV) were extracted from tags_resized\\ (224x224, squashed) with
MediaPipe static_image_mode=True; predict_video.py extracts from the native frame. For a
stratified sample of training frames we compute, using predict_video's OWN functions:
  csv     : the exact training pose vector (CSV row, fold standardizer)
  re224   : re-extraction from the 224x224 image (reproducibility of the CSV in this env)
  native  : extraction from the native tag_image_final image (what predict_video would see)
  zero    : no pose
and the OOF model's P(correct) (each frame scored ONLY by the fold model it was test for)
for each. Plus image-orientation sensitivity: the same image rotated 90 deg CW / CCW.
MediaPipe runs in static mode for all variants; predict_video's video-tracking mode is a
separate, unmeasured factor. Output -> results/audit/a8_*
"""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch, cv2
from PIL import Image
from torchvision import transforms
from common import paths as P, safe_io
from common.hybrid_model import load_fold

sys.path.insert(0, str(P.PO_SCRIPTS))
import predict_video as pv                      # import-safe (verified 2026-10-27)
import mediapipe as mp
from ultralytics import YOLO

OUT = P.P2_RESULTS / "audit"
N_PER_EX = 200
EVAL_TFM = transforms.Compose([transforms.Resize((P.IMG_SIZE, P.IMG_SIZE)), transforms.ToTensor(),
                               transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def read_bgr(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def extract(img, exercise, det, kp, pose):
    if exercise == "squat":
        h, w = img.shape[:2]
        crop, _ = pv.crop_largest_person(img, det)
        if crop is None: return None, "no_person"
        yk, ykn = pv.extract_yolo_keypoints(crop, kp)
        ya = pv.calc_yolo_angles(ykn)
        r = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if not r.pose_landmarks: return None, "no_pose"
        f = pv.extract_mediapipe_squat_features(r.pose_landmarks.landmark)
        if f["mp_length_shoulders"] < pv.MIN_SHOULDER_LENGTH: return None, "too_small"
        if yk: f.update(yk)
        if ya: f.update(ya)
        return f, "ok"
    r = pose.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not r.pose_landmarks: return None, "no_pose"
    return pv.extract_bench_features(r.pose_landmarks.landmark), "ok"


def std_vec(raw, exercise, std):
    """training make_pose_vector on a raw dict/Series -> (vec, present)."""
    vec = np.zeros(P.POSE_PAD, np.float32)
    if raw is None: return vec, False
    cols = std["squat_cols"] if exercise == "squat" else std["bench_cols"]
    mu = np.array(std["sq_mu"] if exercise == "squat" else std["bn_mu"])
    sd = np.array(std["sq_sd"] if exercise == "squat" else std["bn_sd"])
    x = np.array([raw.get(c, np.nan) for c in cols], np.float64)
    vec[:len(cols)] = np.nan_to_num((x - mu) / sd, nan=0.0)
    return vec, True


def main():
    fr = pd.read_csv(OUT / "a1_frames.csv", encoding="utf-8-sig").drop_duplicates("filename")
    sq = pd.read_csv(P.SQUAT_CSV, encoding="utf-8-sig").drop_duplicates("filename", keep="last").set_index("filename")
    bn = pd.read_csv(P.BENCH_CSV, encoding="utf-8-sig").drop_duplicates("filename", keep="last").set_index("filename")
    rng = np.random.default_rng(P.SEED)
    sample = pd.concat([g.iloc[rng.choice(len(g), N_PER_EX, replace=False)]
                        for _, g in fr.groupby("exercise")]).reset_index(drop=True)

    det, kp = YOLO(str(P.YOLO_DET_WEIGHTS)), YOLO(str(P.YOLO_POSE_WEIGHTS))
    mk = lambda: mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2,
                                        enable_segmentation=False, min_detection_confidence=0.5)
    pose_224, pose_nat = mk(), mk()

    rows, raws = [], []
    for r in sample.itertuples():
        nat = read_bgr(P.FINAL / r.used_path)
        small = read_bgr(P.TAGS_RESIZED / r.resized_folder / r.filename)
        if r.exercise == "squat" and small.shape[1] > small.shape[0]:      # fix_rotation (no-op at 224x224)
            small = cv2.rotate(small, cv2.ROTATE_90_CLOCKWISE)
        f224, s224 = extract(small, r.exercise, det, kp, pose_224)
        fnat, snat = extract(nat, r.exercise, det, kp, pose_nat)
        tab = sq if r.exercise == "squat" else bn
        csv_raw = tab.loc[r.filename].to_dict() if r.filename in tab.index else None
        raws.append((csv_raw, f224, fnat))
        rows.append(dict(filename=r.filename, video=r.video, fold=r.fold, exercise=r.exercise,
                         label=r.label, w=r.width, h=r.height, csv_present=csv_raw is not None,
                         re224_status=s224, native_status=snat))
    df = pd.DataFrame(rows)

    device = torch.device("cuda")
    variants = ["csv", "re224", "native", "zero", "rot_cw", "rot_ccw"]
    probs = {v: np.full(len(df), np.nan) for v in variants}
    drift_224, drift_nat = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for k in range(P.N_FOLDS):
        ids = np.nonzero(df.fold.values == k)[0]
        if not len(ids): continue
        model, meta, _ = load_fold(k, device)
        std = meta["pose_standardizer"]
        for i in ids:
            ex = df.exercise[i]; csv_raw, f224, fnat = raws[i]
            v_csv, _ = std_vec(csv_raw, ex, std)
            v_224, p224 = std_vec(f224, ex, std)
            v_nat, pnat = std_vec(fnat, ex, std)
            dim = P.SQUAT_DIM if ex == "squat" else P.BENCH_DIM
            if csv_raw is not None and p224: drift_224[i] = np.abs(v_224[:dim] - v_csv[:dim]).mean()
            if csv_raw is not None and pnat: drift_nat[i] = np.abs(v_nat[:dim] - v_csv[:dim]).mean()
            img = Image.open(P.FINAL / sample.used_path[i]).convert("RGB")
            imgs = [img, img, img, img, img.transpose(Image.ROTATE_270), img.transpose(Image.ROTATE_90)]
            poses = [v_csv, v_224, v_nat, np.zeros_like(v_csv), v_csv, v_csv]
            x = torch.stack([EVAL_TFM(im) for im in imgs]).to(device)
            pz = torch.from_numpy(np.stack(poses)).to(device)
            e = torch.full((len(imgs),), P.EX2ID[ex], dtype=torch.long, device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                out = model(x, pz, e).float().softmax(1)[:, 1].cpu().numpy()
            for v, p in zip(variants, out): probs[v][i] = p
        del model; torch.cuda.empty_cache()
    for v in variants: df[f"p_{v}"] = probs[v]
    df["drift_re224_z"] = drift_224; df["drift_native_z"] = drift_nat
    df["landscape"] = df.w > df.h
    safe_io.write_csv(df, OUT / "a8_skew_frames.csv")

    summ = {}
    for ex, g in df.groupby("exercise"):
        s = {"n": len(g),
             "pose_detect_csv": int(g.csv_present.sum()),
             "pose_detect_re224": int((g.re224_status == "ok").sum()),
             "pose_detect_native": int((g.native_status == "ok").sum()),
             "detect_table_csv_x_native": pd.crosstab(g.csv_present, g.native_status == "ok")
                 .rename(index=str, columns=str).to_dict(),
             "re224_reproduces_csv_median_abs_z": round(float(np.nanmedian(g.drift_re224_z)), 4),
             "native_vs_csv_median_abs_z": round(float(np.nanmedian(g.drift_native_z)), 4),
             "native_vs_csv_p75_abs_z": round(float(np.nanpercentile(g.drift_native_z, 75)), 4)}
        base = g.p_csv.values
        for v in ["re224", "native", "zero", "rot_cw", "rot_ccw"]:
            m = ~np.isnan(g[f"p_{v}"].values)
            d = np.abs(g[f"p_{v}"].values - base)
            s[f"{v}_mean_abs_dp"] = round(float(d[m].mean()), 4)
            s[f"{v}_flip_rate"] = round(float(((g[f"p_{v}"] >= .5) != (g.p_csv >= .5)).mean()), 4)
        for v in variants:
            s[f"acc_{v}"] = round(float(((g[f"p_{v}"] >= .5).astype(int) == g.label).mean()), 4)
        hc = g[g.csv_present]
        s["among_csv_pose_frames"] = {
            "n": len(hc),
            "native_flip_rate": round(float(((hc.p_native >= .5) != (hc.p_csv >= .5)).mean()), 4),
            "native_mean_abs_dp": round(float(np.abs(hc.p_native - hc.p_csv).mean()), 4)}
        s["landscape_frames"] = int(g.landscape.sum())
        for name, sub in (("landscape", g[g.landscape]), ("portrait", g[~g.landscape])):
            if len(sub):
                s[f"rot_flip_rate_{name}"] = {
                    "cw": round(float(((sub.p_rot_cw >= .5) != (sub.p_csv >= .5)).mean()), 4),
                    "ccw": round(float(((sub.p_rot_ccw >= .5) != (sub.p_csv >= .5)).mean()), 4)}
        summ[ex] = s
    safe_io.write_json(OUT / "a8_summary.json", summ)
    import json; print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
