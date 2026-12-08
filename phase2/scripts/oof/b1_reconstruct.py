"""
b1_reconstruct.py — Stage 2A: reconstruct the ORIGINAL cross-validation evaluation (inference only).

For every fold k the saved checkpoint best_hybrid_fold{k}.pth is evaluated on the exact val and
test rows the training run used, with the exact eval pipeline of hybrid_cv_training.py:
  * same CSV files (tag_image_final\\ copies, byte-identical to project_organized\\data)
  * build_image_map (os.walk + setdefault), PIL open, Resize((384,384)), ImageNet normalisation
  * pose from the CSVs, per-fold standardizer recomputed from the train split and asserted
    EQUAL to the one stored in the checkpoint (proves the train/val split is reconstructed)
  * DataLoader batch 16, no shuffle, 4 workers; model.eval(), no_grad, FP16 autocast; argmax
  * metrics computed exactly as train_one_fold() did
Acceptance: per-fold val+test confusion matrices identical to cv_summary_hybrid.json.
Outputs -> results/oof/
"""
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from common import paths as P, safe_io
from common.hybrid_model import load_fold

OUT = P.P2_RESULTS / "oof"

# ---- CONFIG (values from hybrid_cv_training.py) ----
IMAGE_ROOT = str(P.TAG_IMAGE_FINAL)
FOLDS_CSV  = str(P.TAG_IMAGE_FINAL / "dataset_folds.csv")
SQUAT_CSV  = str(P.TAG_IMAGE_FINAL / "squat_features.csv")
BENCH_CSV  = str(P.TAG_IMAGE_FINAL / "bench_features.csv")
N_FOLDS, IMG_SIZE, BATCH_SIZE, NUM_WORKERS, SEED = 5, 384, 16, 4, 42
VAL_FRACTION_OF_TRAIN = 0.176
SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID = {"squat": 0, "bench": 1}


# ================= verbatim from hybrid_cv_training.py =================
def build_image_map(root):
    mp = {}
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                mp.setdefault(f, os.path.join(dp, f))
    return mp


def load_raw_pose():
    sq = pd.read_csv(SQUAT_CSV, encoding="utf-8-sig")
    bn = pd.read_csv(BENCH_CSV, encoding="utf-8-sig")
    sq_cols = [c for c in sq.columns if c != "filename"]
    bn_cols = [c for c in bn.columns if c != "filename"]
    assert len(sq_cols) == SQUAT_DIM, f"squat dim {len(sq_cols)} != {SQUAT_DIM}"
    assert len(bn_cols) == BENCH_DIM, f"bench dim {len(bn_cols)} != {BENCH_DIM}"
    sq_map = {r["filename"]: r[sq_cols].to_numpy(dtype=np.float64) for _, r in sq.iterrows()}
    bn_map = {r["filename"]: r[bn_cols].to_numpy(dtype=np.float64) for _, r in bn.iterrows()}
    return sq_map, bn_map, sq_cols, bn_cols


def fold_standardizer(sq_map, bn_map, train_df):
    def stats(fmap, files):
        mat = np.array([fmap[f] for f in files if f in fmap], dtype=np.float64)
        mu = np.nanmean(mat, axis=0); sd = np.nanstd(mat, axis=0); sd[sd < 1e-6] = 1.0
        return mu, sd
    sq_mu, sq_sd = stats(sq_map, train_df[train_df.exercise == "squat"]["filename"])
    bn_mu, bn_sd = stats(bn_map, train_df[train_df.exercise == "bench"]["filename"])
    assert np.isfinite(sq_mu).all() and np.isfinite(bn_mu).all()
    return dict(sq_map=sq_map, bn_map=bn_map, sq_mu=sq_mu, sq_sd=sq_sd, bn_mu=bn_mu, bn_sd=bn_sd)


def make_pose_vector(fn, exercise, pt):
    vec = np.zeros(POSE_PAD, dtype=np.float32)
    if exercise == "squat" and fn in pt["sq_map"]:
        x = (pt["sq_map"][fn] - pt["sq_mu"]) / pt["sq_sd"]
        vec[:SQUAT_DIM] = np.nan_to_num(x, nan=0.0); return vec, True
    if exercise == "bench" and fn in pt["bn_map"]:
        x = (pt["bn_map"][fn] - pt["bn_mu"]) / pt["bn_sd"]
        vec[:BENCH_DIM] = np.nan_to_num(x, nan=0.0); return vec, True
    return vec, False


class HybridDataset(Dataset):
    def __init__(self, rows, image_map, pose_tables, tfm):
        self.rows = rows.reset_index(drop=True)
        self.image_map = image_map; self.pt = pose_tables; self.tfm = tfm
        self.pose = np.zeros((len(self.rows), POSE_PAD), dtype=np.float32)
        self.present = np.zeros(len(self.rows), dtype=bool)
        for i, r in self.rows.iterrows():
            v, p = make_pose_vector(r["filename"], r["exercise"], pose_tables)
            self.pose[i] = v; self.present[i] = p

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        path = self.image_map.get(r["filename"])
        try:
            img = Image.open(path).convert("RGB") if path else Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        img = self.tfm(img)
        return (img, torch.from_numpy(self.pose[idx]),
                torch.tensor(EX2ID[r["exercise"]], dtype=torch.long),
                torch.tensor(bool(self.present[idx])),
                torch.tensor(int(r["label"]), dtype=torch.long))


EVAL_TFM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def carve_val(train_videos_df, sq_map, bn_map, seed):
    vinfo = (train_videos_df.groupby("video")
             .agg(exercise=("exercise", "first"), pos=("label", "mean")).reset_index())
    vinfo["stratum"] = vinfo["exercise"] + "_" + (vinfo["pos"] >= 0.5).astype(int).astype(str)
    rng = np.random.default_rng(seed)
    val_videos = []
    for s, grp in vinfo.groupby("stratum"):
        vids = grp["video"].sample(frac=1.0, random_state=seed).tolist()
        k = max(1, int(round(len(vids) * VAL_FRACTION_OF_TRAIN)))
        val_videos += vids[:k]
    return set(val_videos)
# ================= end verbatim =================


def evaluate(model, loader, device):
    """run_epoch(train=False) without the loss; also keeps the raw logits."""
    model.eval()
    logits, preds, gts, present = [], [], [], []
    with torch.no_grad():
        for img, pose, ex, pres, y in loader:
            img, pose, ex = img.to(device), pose.to(device), ex.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(img, pose, ex)
            preds.extend(out.argmax(1).cpu().numpy()); gts.extend(y.numpy())
            logits.append(out.float().cpu().numpy()); present.extend(pres.numpy())
    return np.concatenate(logits), np.array(gts), np.array(preds), np.array(present)


def fold_metrics(gts, preds, sdf):
    """identical arithmetic to train_one_fold()."""
    acc = accuracy_score(gts, preds) * 100
    p, r, f1, _ = precision_recall_fscore_support(gts, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(gts, preds, labels=[0, 1])
    p_c, r_c, f_c, _ = precision_recall_fscore_support(gts, preds, labels=[0, 1], average=None, zero_division=0)
    per_ex = {}
    for ex in ("squat", "bench"):
        mask = (sdf["exercise"] == ex).values
        if mask.sum(): per_ex[ex] = round(accuracy_score(gts[mask], preds[mask]) * 100, 2)
    return {"acc": round(acc, 2), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "confusion_matrix": cm.tolist(), "class0_wrong_recall": round(float(r_c[0]), 4),
            "class1_correct_recall": round(float(r_c[1]), 4), "per_exercise_acc": per_ex}


def main():
    device = torch.device("cuda")
    orig = json.loads(P.CV_SUMMARY_HYBRID.read_text(encoding="utf-8"))
    folds_df = pd.read_csv(FOLDS_CSV)
    image_map = build_image_map(IMAGE_ROOT)
    sq_map, bn_map, sq_cols, bn_cols = load_raw_pose()
    print(f"rows={len(folds_df)} images={len(image_map)} sq_pose={len(sq_map)} bn_pose={len(bn_map)}")

    comparison, pred_rows, split_rows = [], [], []
    for fold in range(N_FOLDS):
        test_df = folds_df[folds_df.fold == fold]
        rest_df = folds_df[folds_df.fold != fold]
        val_videos = carve_val(rest_df, sq_map, bn_map, seed=SEED + fold)
        val_df = rest_df[rest_df.video.isin(val_videos)]
        train_df = rest_df[~rest_df.video.isin(val_videos)]
        pt = fold_standardizer(sq_map, bn_map, train_df)

        model, meta, h = load_fold(fold, device)
        st = meta["pose_standardizer"]
        std_equal = {k: bool(np.array_equal(pt[k], np.array(st[k], dtype=np.float64)))
                     for k in ("sq_mu", "sq_sd", "bn_mu", "bn_sd")}
        std_equal["squat_cols"] = st["squat_cols"] == sq_cols
        std_equal["bench_cols"] = st["bench_cols"] == bn_cols
        for v in sorted(val_videos):
            split_rows.append(dict(fold=fold, video=v, split="val"))

        for split, sdf in (("val", val_df), ("test", test_df)):
            ds = HybridDataset(sdf, image_map, pt, EVAL_TFM)
            dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                            pin_memory=True, drop_last=False)
            logits, gts, preds, present = evaluate(model, dl, device)
            res = fold_metrics(gts, preds, sdf.reset_index(drop=True))
            o = orig["per_fold"][fold][split]
            same = {k: res[k] == o[k] for k in o}
            comparison.append(dict(fold=fold, split=split, n=len(sdf), videos=sdf.video.nunique(),
                                   cm_identical=same["confusion_matrix"], all_metrics_identical=all(same.values()),
                                   mismatched_keys=";".join(k for k, v in same.items() if not v),
                                   acc_orig=o["acc"], acc_recon=res["acc"],
                                   cm_orig=o["confusion_matrix"], cm_recon=res["confusion_matrix"],
                                   recon=res, standardizer_equal=std_equal, ckpt_sha16=h[:16]))
            p1 = torch.softmax(torch.from_numpy(logits), 1)[:, 1].numpy()
            s = sdf.reset_index(drop=True)
            for i in range(len(s)):
                pred_rows.append(dict(fold=fold, split=split, row=i, filename=s.filename[i], video=s.video[i],
                                      exercise=s.exercise[i], camera_angle=s.camera_angle[i], label=int(s.label[i]),
                                      pose_present=bool(present[i]), logit0=float(logits[i, 0]),
                                      logit1=float(logits[i, 1]), p_correct=float(p1[i]), pred=int(preds[i])))
            print(f"fold {fold} {split:4s} n={len(sdf):5d} acc {o['acc']:6.2f} -> {res['acc']:6.2f} "
                  f"CM identical={same['confusion_matrix']} all={all(same.values())} std_equal={all(std_equal.values())}")
        del model; torch.cuda.empty_cache()

    preds = pd.DataFrame(pred_rows)
    safe_io.write_csv(preds[preds.split == "test"], OUT / "oof_predictions_test.csv")
    safe_io.write_csv(preds[preds.split == "val"], OUT / "val_predictions.csv")
    safe_io.write_csv(pd.DataFrame(split_rows), OUT / "reconstructed_val_videos.csv")
    safe_io.write_json(OUT / "b1_reconstruction_comparison.json", comparison)
    ok = all(c["all_metrics_identical"] and all(c["standardizer_equal"].values()) for c in comparison)
    safe_io.write_json(OUT / "b1_status.json", {"reconstruction_identical": ok,
                                                "n_checks": len(comparison),
                                                "failed": [f"fold{c['fold']}-{c['split']}" for c in comparison
                                                           if not c["all_metrics_identical"]]})
    print("RECONSTRUCTION IDENTICAL:", ok)


if __name__ == "__main__":
    main()
