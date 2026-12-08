"""
pose_only_cv.py
==================================================================
5-FOLD CV for a pose-only (no image branch) exercise-form classifier.

DIAGNOSTIC PURPOSE (agreed in PROJECT_CONTEXT.md §7 / Option A):
  Does pose generalize better across folds than pixels?
  - If pose-only squat std drops well below 27.5% (hybrid's squat std):
    the image branch was memorizing person identity -> lean harder on pose.
  - If squat std stays high: data ceiling (too few independent sources of
    wrong squats), not a model failure. Reframe the project honestly.

Design decisions:
  * OPTION A: each split is filtered to pose-PRESENT frames only. This is
    intentional -- we are not trying to beat hybrid accuracy (which sees all
    frames); we are asking whether pose features generalise across folds.
  * Same 5 video-grouped folds (dataset_folds.csv -- DO NOT REGENERATE).
  * Same val carving: ~15% of training videos, grouped, stratified by
    exercise x dominant_label, seed = SEED + fold.
  * Same per-fold standardisation: train-fold stats only, per exercise.
  * NO modality dropout: all samples have pose by construction (filtered).
  * Per-exercise MLPs routed by exercise_id (separate squat / bench).
  * index_copy_ for routing -- scatter-assignment crashes with mixed dtypes
    under mixed precision (same fix as hybrid).
  * LayerNorm (not BatchNorm) -- routing can produce size-1 sub-batches.
  * Output to cv_outputs/ with tag "pose", format compatible with
    compare_results.py --cv --hybrid ... --baseline ...

Run:
    python C:\\final_project\\scripts\\pose_only_cv.py

Install:
    pip install torch pandas numpy scikit-learn matplotlib seaborn
==================================================================
"""

import os, json, random, logging
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# CONFIG
# =========================================================
FOLDS_CSV   = r"C:\final_project\tag_image_final\dataset_folds.csv"
SQUAT_CSV   = r"C:\final_project\tag_image_final\squat_features.csv"
BENCH_CSV   = r"C:\final_project\tag_image_final\bench_features.csv"

N_FOLDS     = 5
BATCH_SIZE  = 128
MAX_EPOCHS  = 60
LR          = 1e-3
WEIGHT_DECAY = 1e-3
LABEL_SMOOTH = 0.05
DROPOUT     = 0.4
EARLY_STOP_PATIENCE = 10
VAL_FRACTION_OF_TRAIN = 0.176   # same fraction as hybrid
NUM_WORKERS = 4
SEED        = 42
OUTPUT_DIR  = r"C:\final_project\cv_outputs"
TAG         = "pose"

SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID = {"squat": 0, "bench": 1}

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(OUTPUT_DIR, f"{TAG}_cv_training.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# =========================================================
# Pose data loading
# =========================================================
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


def filter_pose_present(df, sq_map, bn_map):
    """Keep only rows where a pose vector exists (Option A)."""
    mask = df.apply(
        lambda r: (
            (r["exercise"] == "squat" and r["filename"] in sq_map) or
            (r["exercise"] == "bench" and r["filename"] in bn_map)
        ),
        axis=1
    )
    return df[mask]


def fold_standardizer(sq_map, bn_map, train_df):
    """Per-exercise standardisation computed on training-fold frames only."""
    def stats(fmap, files):
        mat = np.array([fmap[f] for f in files if f in fmap], dtype=np.float64)
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0); sd[sd < 1e-6] = 1.0
        return mu, sd
    sq_mu, sq_sd = stats(sq_map, train_df[train_df.exercise == "squat"]["filename"])
    bn_mu, bn_sd = stats(bn_map, train_df[train_df.exercise == "bench"]["filename"])
    assert np.isfinite(sq_mu).all() and np.isfinite(bn_mu).all()
    return dict(sq_map=sq_map, bn_map=bn_map,
                sq_mu=sq_mu, sq_sd=sq_sd, bn_mu=bn_mu, bn_sd=bn_sd)


# =========================================================
# Dataset (pose vectors only -- no image loading)
# =========================================================
class PoseDataset(Dataset):
    def __init__(self, rows, pose_tables):
        self.rows = rows.reset_index(drop=True)
        pt = pose_tables
        self.pose = np.zeros((len(self.rows), POSE_PAD), dtype=np.float32)
        for i, r in self.rows.iterrows():
            fn, ex = r["filename"], r["exercise"]
            if ex == "squat" and fn in pt["sq_map"]:
                x = (pt["sq_map"][fn] - pt["sq_mu"]) / pt["sq_sd"]
                self.pose[i, :SQUAT_DIM] = np.nan_to_num(x, nan=0.0)
            elif ex == "bench" and fn in pt["bn_map"]:
                x = (pt["bn_map"][fn] - pt["bn_mu"]) / pt["bn_sd"]
                self.pose[i, :BENCH_DIM] = np.nan_to_num(x, nan=0.0)

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        return (
            torch.from_numpy(self.pose[idx]),
            torch.tensor(EX2ID[r["exercise"]], dtype=torch.long),
            torch.tensor(int(r["label"]), dtype=torch.long),
        )


# =========================================================
# Model: per-exercise MLPs, index_copy_ routing
# =========================================================
class PoseOnlyModel(nn.Module):
    """
    Separate MLPs for squat (184-d) and bench (27-d), routed by exercise_id.
    Uses index_copy_ (not scatter) to avoid dtype crashes under mixed precision.
    Uses LayerNorm so size-1 sub-batches from routing don't crash.
    """
    def __init__(self, drop=DROPOUT):
        super().__init__()
        # Squat: 184 features -- deeper MLP to exploit the richer feature set
        self.sq_mlp = nn.Sequential(
            nn.Linear(SQUAT_DIM, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(drop * 0.7),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(drop * 0.5),
            nn.Linear(128, 2),
        )
        # Bench: 27 features -- shallower MLP (fewer inputs; over-parameterising is risky)
        self.bn_mlp = nn.Sequential(
            nn.Linear(BENCH_DIM, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(128, 64),  nn.LayerNorm(64),  nn.ReLU(), nn.Dropout(drop * 0.7),
            nn.Linear(64, 2),
        )

    def forward(self, pose, ex_id):
        B, dev = pose.size(0), pose.device
        sq_idx = torch.nonzero(ex_id == 0, as_tuple=False).squeeze(1)
        bn_idx = torch.nonzero(ex_id == 1, as_tuple=False).squeeze(1)
        parts = []
        if sq_idx.numel() > 0:
            parts.append((sq_idx, self.sq_mlp(pose[sq_idx, :SQUAT_DIM])))
        if bn_idx.numel() > 0:
            parts.append((bn_idx, self.bn_mlp(pose[bn_idx, :BENCH_DIM])))
        ref_dtype = parts[0][1].dtype if parts else pose.dtype
        out = torch.zeros(B, 2, device=dev, dtype=ref_dtype)
        for idx, logits in parts:
            out.index_copy_(0, idx, logits)
        return out


# =========================================================
# Train / eval helpers
# =========================================================
def run_epoch(model, loader, criterion, optimizer, device, scaler, train):
    model.train() if train else model.eval()
    tot_loss, preds, gts = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for pose, ex, y in loader:
            pose, ex, y = pose.to(device), ex.to(device), y.to(device)
            if train:
                optimizer.zero_grad()
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                                dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(pose, ex)
                loss = criterion(out, y)
            if train:
                if scaler:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            tot_loss += loss.item() * pose.size(0)
            preds.extend(out.argmax(1).cpu().numpy())
            gts.extend(y.cpu().numpy())
    n = len(loader.dataset)
    return tot_loss / n, accuracy_score(gts, preds) * 100, np.array(gts), np.array(preds)


def plot_history(hist, path, title):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].plot(ep, hist["train_loss"], "o-", label="Train Loss")
    ax[0].plot(ep, hist["val_loss"],   "s-", label="Val Loss")
    ax[0].set_title(f"Loss — {title}"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
    ax[0].legend(); ax[0].grid(True)
    ax[1].plot(ep, hist["train_acc"], "o-", label="Train Accuracy")
    ax[1].plot(ep, hist["val_acc"],   "s-", label="Val Accuracy")
    ax[1].set_title(f"Accuracy — {title}"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy (%)")
    ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def save_confusion(gts, preds, path, title):
    cm = confusion_matrix(gts, preds, labels=[0, 1])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title); plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return cm


def carve_val(train_videos_df, seed):
    """
    Carve a grouped val split from training videos, stratified by exercise x dominant_label.
    Identical logic to hybrid_cv_training.py (same fraction, same seed pattern).
    """
    vinfo = (train_videos_df.groupby("video")
             .agg(exercise=("exercise", "first"), pos=("label", "mean"))
             .reset_index())
    vinfo["stratum"] = vinfo["exercise"] + "_" + (vinfo["pos"] >= 0.5).astype(int).astype(str)
    val_videos = []
    for _, grp in vinfo.groupby("stratum"):
        vids = grp["video"].sample(frac=1.0, random_state=seed).tolist()
        k = max(1, int(round(len(vids) * VAL_FRACTION_OF_TRAIN)))
        val_videos += vids[:k]
    return set(val_videos)


# =========================================================
# One fold
# =========================================================
def train_one_fold(fold, folds_df, sq_map, bn_map, sq_cols, bn_cols, device):
    # 1. video-grouped split (same logic as hybrid)
    test_df = folds_df[folds_df.fold == fold]
    rest_df = folds_df[folds_df.fold != fold]
    val_videos = carve_val(rest_df, seed=SEED + fold)
    val_df   = rest_df[rest_df.video.isin(val_videos)]
    train_df = rest_df[~rest_df.video.isin(val_videos)]

    # 2. OPTION A: restrict each split to pose-present frames
    train_df = filter_pose_present(train_df, sq_map, bn_map)
    val_df   = filter_pose_present(val_df,   sq_map, bn_map)
    test_df  = filter_pose_present(test_df,  sq_map, bn_map)

    log.info(f"[fold {fold}] (pose-present only) "
             f"train={len(train_df)} val={len(val_df)} test={len(test_df)} "
             f"| videos tr={train_df.video.nunique()} "
             f"va={val_df.video.nunique()} te={test_df.video.nunique()}")

    # 3. standardise using training-fold stats only
    pt = fold_standardizer(sq_map, bn_map, train_df)

    ds = {
        "train": PoseDataset(train_df, pt),
        "val":   PoseDataset(val_df,   pt),
        "test":  PoseDataset(test_df,  pt),
    }
    dl = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=(k == "train"),
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                        drop_last=(k == "train"))
          for k, v in ds.items()}

    counts = np.bincount(train_df["label"].values, minlength=2)
    cw = counts.sum() / (2 * np.maximum(counts, 1))
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    model     = PoseOnlyModel(drop=DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_val, best_state, patience = 0.0, None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tl, ta, _, _ = run_epoch(model, dl["train"], criterion, optimizer, device, scaler, True)
        vl, va, _, _ = run_epoch(model, dl["val"],   criterion, optimizer, device, scaler, False)
        scheduler.step()
        for k, v in zip(hist, (tl, ta, vl, va)):
            hist[k].append(v)
        log.info(f"[fold {fold}] Epoch {epoch:02d}/{MAX_EPOCHS} | "
                 f"Train {tl:.4f}/{ta:.2f} | Val {vl:.4f}/{va:.2f}")
        if va > best_val:
            best_val, patience = va, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                log.info(f"[fold {fold}] early stop at epoch {epoch} "
                         f"(best val {best_val:.2f})")
                break

    plot_history(hist,
                 os.path.join(OUTPUT_DIR, f"history_{TAG}_fold{fold}.png"),
                 f"{TAG} fold{fold}")
    if best_state:
        model.load_state_dict(best_state)

    torch.save({
        "model":      model.state_dict(),
        "pose_only":  True,
        "pose_standardizer": {
            "sq_mu": pt["sq_mu"].tolist(), "sq_sd": pt["sq_sd"].tolist(),
            "bn_mu": pt["bn_mu"].tolist(), "bn_sd": pt["bn_sd"].tolist(),
            "squat_cols": sq_cols, "bench_cols": bn_cols,
        },
        "best_val_acc": best_val,
    }, os.path.join(OUTPUT_DIR, f"best_{TAG}_fold{fold}.pth"))

    fold_res = {"fold": fold, "best_val_acc": round(best_val, 2),
                "epochs_run": len(hist["train_loss"])}

    for split in ("val", "test"):
        _, acc, gts, preds = run_epoch(
            model, dl[split], criterion, optimizer, device, scaler, False)
        p, r, f1, _ = precision_recall_fscore_support(
            gts, preds, average="weighted", zero_division=0)
        cm = save_confusion(
            gts, preds,
            os.path.join(OUTPUT_DIR, f"{split}_cm_{TAG}_fold{fold}.png"),
            f"{split} CM ({TAG} fold{fold})")
        _, r_c, _, _ = precision_recall_fscore_support(
            gts, preds, labels=[0, 1], average=None, zero_division=0)

        # per-exercise accuracy -- sdf aligns with loader (no shuffle on val/test)
        sdf = ({"val": val_df, "test": test_df}[split]).reset_index(drop=True)
        per_ex = {}
        for ex in ("squat", "bench"):
            mask = (sdf["exercise"] == ex).values
            if mask.sum():
                per_ex[ex] = round(accuracy_score(gts[mask], preds[mask]) * 100, 2)

        fold_res[split] = {
            "acc": round(acc, 2),
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "confusion_matrix": cm.tolist(),
            "class0_wrong_recall":   round(float(r_c[0]), 4),
            "class1_correct_recall": round(float(r_c[1]), 4),
            "per_exercise_acc": per_ex,
        }

    log.info(f"[fold {fold}] TEST acc={fold_res['test']['acc']} "
             f"class0_recall={fold_res['test']['class0_wrong_recall']} "
             f"per_ex={fold_res['test']['per_exercise_acc']}")
    return fold_res


# =========================================================
# Summarize + main
# =========================================================
def summarize(folds):
    def ms(getter):
        vals = [getter(f) for f in folds]
        return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)
    out = {}
    for split in ("val", "test"):
        out[split] = {
            "acc_mean_std":                  ms(lambda f: f[split]["acc"]),
            "f1_mean_std":                   ms(lambda f: f[split]["f1"]),
            "class0_wrong_recall_mean_std":  ms(lambda f: f[split]["class0_wrong_recall"]),
        }
        for ex in ("squat", "bench"):
            vals = [f[split]["per_exercise_acc"].get(ex) for f in folds
                    if f[split]["per_exercise_acc"].get(ex) is not None]
            if vals:
                out[split][f"{ex}_acc_mean_std"] = [
                    round(float(np.mean(vals)), 2),
                    round(float(np.std(vals)), 2),
                ]
    return out


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"=== POSE-ONLY CV | device={device} | folds={N_FOLDS} | "
             f"pose_present_frames_only=True (Option A) ===")

    folds_df = pd.read_csv(FOLDS_CSV)
    sq_map, bn_map, sq_cols, bn_cols = load_raw_pose()

    total   = len(folds_df)
    present = len(filter_pose_present(folds_df, sq_map, bn_map))
    log.info(f"Pose-present frames: {present}/{total} ({100*present/total:.1f}%) "
             f"-- these are the frames used for all train/val/test splits.")

    all_folds = []
    for fold in range(N_FOLDS):
        log.info(f"\n================  FOLD {fold}/{N_FOLDS-1}  ================")
        all_folds.append(
            train_one_fold(fold, folds_df, sq_map, bn_map, sq_cols, bn_cols, device)
        )

    summary_data = {
        "tag":       TAG,
        "use_pose":  True,
        "pose_only": True,
        "n_folds":   N_FOLDS,
        "img_size":  None,
        "per_fold":  all_folds,
        "summary":   summarize(all_folds),
    }
    out_path = os.path.join(OUTPUT_DIR, f"cv_summary_{TAG}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    s = summary_data["summary"]
    log.info("\n==================== POSE-ONLY CV SUMMARY ====================")
    log.info(f"  TEST acc          : {s['test']['acc_mean_std'][0]:.2f} "
             f"+/- {s['test']['acc_mean_std'][1]:.2f} %")
    log.info(f"  TEST f1           : {s['test']['f1_mean_std'][0]:.3f} "
             f"+/- {s['test']['f1_mean_std'][1]:.3f}")
    log.info(f"  TEST wrong-recall : {s['test']['class0_wrong_recall_mean_std'][0]:.3f} "
             f"+/- {s['test']['class0_wrong_recall_mean_std'][1]:.3f}")
    if "squat_acc_mean_std" in s["test"]:
        sq = s["test"]["squat_acc_mean_std"]
        log.info(f"  TEST squat acc    : {sq[0]:.2f} +/- {sq[1]:.2f} %  "
                 f"<-- compare to hybrid 76.73 +/- 27.51 %")
    if "bench_acc_mean_std" in s["test"]:
        bn = s["test"]["bench_acc_mean_std"]
        log.info(f"  TEST bench acc    : {bn[0]:.2f} +/- {bn[1]:.2f} %  "
                 f"<-- compare to hybrid 78.68 +/- 9.22 %")
    log.info(f"\n  DIAGNOSTIC:")
    log.info(f"    Hybrid squat std = 27.51 %.  Pose-only squat std = "
             f"{s['test'].get('squat_acc_mean_std', [None, None])[1]}")
    log.info(f"    If pose std << 27.5 : image branch was memorising identity -> lean on pose")
    log.info(f"    If pose std stays high: data ceiling (too few wrong-squat sources) -> reframe project")
    log.info(f"\n  To compare with hybrid:")
    log.info(f"    python compare_results.py --cv "
             f"--hybrid cv_outputs/cv_summary_hybrid.json "
             f"--baseline cv_outputs/cv_summary_pose.json")
    log.info(f"\n  saved {out_path}")


if __name__ == "__main__":
    main()
