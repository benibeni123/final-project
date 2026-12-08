"""
frozen_backbone_cv.py

python C:\\final_project\\scripts\\frozen_backbone_cv.py
==================================================================
Experiment 3: same hybrid architecture, backbone PERMANENTLY FROZEN.

Motivation (from diagnostic results):
  - Hybrid (fine-tuned backbone):  squat acc 76.73 +/- 27.51 %
  - Pose-only (no images):         squat acc 76.96 +/- 16.49 %
  Pose features reduce fold variance (27.5 -> 16.5), suggesting the
  fine-tuned backbone was partially memorising person identity in squats.
  A FROZEN backbone still provides ImageNet image features (useful for
  bench: 58% pose-only -> expected recovery toward hybrid's 78.7%) but
  cannot fine-tune on the training split (so it cannot learn person identity).
  Hypothesis: squat std stays low-ish while bench accuracy recovers.

Changes vs hybrid_cv_training.py (everything else is identical):
  - Backbone frozen from epoch 1; never unfrozen.
  - Optimizer only covers head_parameters() (backbone grads are off).
  - BACKBONE_LR and FREEZE_EPOCHS removed.
  - EARLY_STOP_PATIENCE raised to 10 (heads-only loss curve can be noisier).
  - TAG = "frozen"; output: cv_summary_frozen.json, best_frozen_fold*.pth, etc.
  - Checkpoint includes "frozen_backbone": True.

Compare results:
    python compare_results.py --cv \\
        --hybrid   cv_outputs/cv_summary_hybrid.json \\
        --baseline cv_outputs/cv_summary_frozen.json

Install:
    pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn pillow
==================================================================
"""

import os, json, math, random, logging
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# CONFIG
# =========================================================
IMAGE_ROOT   = r"C:\final_project\tag_image_final"
FOLDS_CSV    = r"C:\final_project\tag_image_final\dataset_folds.csv"
SQUAT_CSV    = r"C:\final_project\tag_image_final\squat_features.csv"
BENCH_CSV    = r"C:\final_project\tag_image_final\bench_features.csv"

N_FOLDS      = 5
IMG_SIZE     = 384
BATCH_SIZE   = 16
MAX_EPOCHS   = 30
HEAD_LR      = 1e-4        # heads + pose encoders only (backbone is frozen)
WEIGHT_DECAY = 5e-4
LABEL_SMOOTH = 0.05
HEAD_DROPOUT = 0.5
POSE_EMB     = 128
MODALITY_DROPOUT    = 0.30
EARLY_STOP_PATIENCE = 10   # raised from 7: heads-only curve can be noisier
VAL_FRACTION_OF_TRAIN = 0.176
NUM_WORKERS  = 4
SEED         = 42
OUTPUT_DIR   = r"C:\final_project\cv_outputs"
TAG          = "frozen"

SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID = {"squat": 0, "bench": 1}

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(OUTPUT_DIR, f"{TAG}_cv_training.log"), encoding="utf-8"),
        logging.StreamHandler(),
    ])
log = logging.getLogger(__name__)


def set_seed(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# =========================================================
# Image map
# =========================================================
def build_image_map(root):
    mp = {}
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                mp.setdefault(f, os.path.join(dp, f))
    return mp


# =========================================================
# Pose tables + per-fold standardisation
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


def fold_standardizer(sq_map, bn_map, train_df):
    def stats(fmap, files):
        mat = np.array([fmap[f] for f in files if f in fmap], dtype=np.float64)
        mu = np.nanmean(mat, axis=0); sd = np.nanstd(mat, axis=0); sd[sd < 1e-6] = 1.0
        return mu, sd
    sq_mu, sq_sd = stats(sq_map, train_df[train_df.exercise == "squat"]["filename"])
    bn_mu, bn_sd = stats(bn_map, train_df[train_df.exercise == "bench"]["filename"])
    assert np.isfinite(sq_mu).all() and np.isfinite(bn_mu).all()
    return dict(sq_map=sq_map, bn_map=bn_map,
                sq_mu=sq_mu, sq_sd=sq_sd, bn_mu=bn_mu, bn_sd=bn_sd)


def make_pose_vector(fn, exercise, pt):
    vec = np.zeros(POSE_PAD, dtype=np.float32)
    if exercise == "squat" and fn in pt["sq_map"]:
        x = (pt["sq_map"][fn] - pt["sq_mu"]) / pt["sq_sd"]
        vec[:SQUAT_DIM] = np.nan_to_num(x, nan=0.0); return vec, True
    if exercise == "bench" and fn in pt["bn_map"]:
        x = (pt["bn_map"][fn] - pt["bn_mu"]) / pt["bn_sd"]
        vec[:BENCH_DIM] = np.nan_to_num(x, nan=0.0); return vec, True
    return vec, False


# =========================================================
# Dataset
# =========================================================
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


def build_transforms():
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE + 40, IMG_SIZE + 40)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.08),
        transforms.ToTensor(), norm,
        transforms.RandomErasing(p=0.25),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), norm,
    ])
    return train_tfm, eval_tfm


# =========================================================
# Model (identical to hybrid_cv_training.py)
# =========================================================
class PoseEncoder(nn.Module):
    def __init__(self, in_dim, out_dim=128, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(p),
            nn.Linear(256, out_dim), nn.LayerNorm(out_dim), nn.ReLU())
    def forward(self, x): return self.net(x)


class FusionHead(nn.Module):
    def __init__(self, img_dim, pose_dim, n_cls=2, p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim + pose_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(p),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(p * 0.7),
            nn.Linear(256, n_cls))
    def forward(self, img, pose):
        x = torch.cat([img, pose], dim=1) if pose.numel() else img
        return self.net(x)


class HybridModel(nn.Module):
    def __init__(self, pose_emb=128, head_drop=0.5):
        super().__init__()
        bb = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.DEFAULT)
        self.img_dim = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.sq_pose = PoseEncoder(SQUAT_DIM, pose_emb)
        self.bn_pose = PoseEncoder(BENCH_DIM, pose_emb)
        self.sq_head = FusionHead(self.img_dim, pose_emb, p=head_drop)
        self.bn_head = FusionHead(self.img_dim, pose_emb, p=head_drop)

    def head_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward(self, img, pose, ex_id):
        feat = self.backbone(img)
        B, dev = img.size(0), img.device
        sq_idx = torch.nonzero(ex_id == 0, as_tuple=False).squeeze(1)
        bn_idx = torch.nonzero(ex_id == 1, as_tuple=False).squeeze(1)
        parts = []
        if sq_idx.numel() > 0:
            pe = self.sq_pose(pose[sq_idx][:, :SQUAT_DIM])
            parts.append((sq_idx, self.sq_head(feat[sq_idx], pe)))
        if bn_idx.numel() > 0:
            pe = self.bn_pose(pose[bn_idx][:, :BENCH_DIM])
            parts.append((bn_idx, self.bn_head(feat[bn_idx], pe)))
        ref_dtype = parts[0][1].dtype if parts else feat.dtype
        out = torch.zeros(B, 2, device=dev, dtype=ref_dtype)
        for idx, logits in parts:
            out.index_copy_(0, idx, logits)
        return out


# =========================================================
# Train / eval helpers
# =========================================================
def apply_modality_dropout(pose, present, p):
    if p <= 0: return pose
    drop = (torch.rand(pose.size(0), device=pose.device) < p) & present
    pose = pose.clone(); pose[drop] = 0.0
    return pose


def run_epoch(model, loader, criterion, optimizer, device, scaler, train, mod_dropout):
    model.train() if train else model.eval()
    tot_loss, preds, gts = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, pose, ex, present, y in loader:
            img, pose, ex, y = img.to(device), pose.to(device), ex.to(device), y.to(device)
            present = present.to(device)
            if train:
                pose = apply_modality_dropout(pose, present, mod_dropout)
                optimizer.zero_grad()
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                                dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(img, pose, ex); loss = criterion(out, y)
            if train:
                if scaler:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            tot_loss += loss.item() * img.size(0)
            preds.extend(out.argmax(1).cpu().numpy()); gts.extend(y.cpu().numpy())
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
    plt.figure(figsize=(7, 6)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title); plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return cm


def carve_val(train_videos_df, seed):
    vinfo = (train_videos_df.groupby("video")
             .agg(exercise=("exercise", "first"), pos=("label", "mean")).reset_index())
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
def train_one_fold(fold, folds_df, image_map, raw_pose, device):
    sq_map, bn_map, sq_cols, bn_cols = raw_pose
    test_df  = folds_df[folds_df.fold == fold]
    rest_df  = folds_df[folds_df.fold != fold]
    val_videos = carve_val(rest_df, seed=SEED + fold)
    val_df   = rest_df[rest_df.video.isin(val_videos)]
    train_df = rest_df[~rest_df.video.isin(val_videos)]

    log.info(f"[fold {fold}] train={len(train_df)} val={len(val_df)} test={len(test_df)} "
             f"(videos: tr={train_df.video.nunique()} "
             f"va={val_df.video.nunique()} te={test_df.video.nunique()})")

    pt = fold_standardizer(sq_map, bn_map, train_df)

    train_tfm, eval_tfm = build_transforms()
    ds = {"train": HybridDataset(train_df, image_map, pt, train_tfm),
          "val":   HybridDataset(val_df,   image_map, pt, eval_tfm),
          "test":  HybridDataset(test_df,  image_map, pt, eval_tfm)}
    dl = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=(k == "train"),
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                        drop_last=(k == "train")) for k, v in ds.items()}

    counts = np.bincount(train_df["label"].values, minlength=2)
    cw = counts.sum() / (2 * np.maximum(counts, 1))
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    model = HybridModel(pose_emb=POSE_EMB, head_drop=HEAD_DROPOUT).to(device)

    # KEY CHANGE: freeze backbone permanently, train heads + pose encoders only
    for p in model.backbone.parameters():
        p.requires_grad = False
    log.info(f"[fold {fold}] backbone FROZEN — "
             f"trainable params: {sum(p.numel() for p in model.head_parameters()):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.head_parameters(), lr=HEAD_LR,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler    = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_val, best_state, patience = 0.0, None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tl, ta, _, _ = run_epoch(model, dl["train"], criterion, optimizer, device, scaler,
                                 True, MODALITY_DROPOUT)
        vl, va, _, _ = run_epoch(model, dl["val"],   criterion, optimizer, device, scaler,
                                 False, 0.0)
        scheduler.step()
        for k, v in zip(hist, (tl, ta, vl, va)): hist[k].append(v)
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
    if best_state: model.load_state_dict(best_state)

    torch.save({
        "model":            model.state_dict(),
        "use_pose":         True,
        "frozen_backbone":  True,
        "img_size":         IMG_SIZE,
        "pose_standardizer": {
            "sq_mu": pt["sq_mu"].tolist(), "sq_sd": pt["sq_sd"].tolist(),
            "bn_mu": pt["bn_mu"].tolist(), "bn_sd": pt["bn_sd"].tolist(),
            "squat_cols": sq_cols, "bench_cols": bn_cols},
        "best_val_acc": best_val,
    }, os.path.join(OUTPUT_DIR, f"best_{TAG}_fold{fold}.pth"))

    fold_res = {"fold": fold, "best_val_acc": round(best_val, 2),
                "epochs_run": len(hist["train_loss"])}
    for split in ("val", "test"):
        _, acc, gts, preds = run_epoch(model, dl[split], criterion, optimizer, device,
                                       scaler, False, 0.0)
        p, r, f1, _ = precision_recall_fscore_support(gts, preds, average="weighted",
                                                      zero_division=0)
        cm = save_confusion(gts, preds,
                            os.path.join(OUTPUT_DIR, f"{split}_cm_{TAG}_fold{fold}.png"),
                            f"{split} CM ({TAG} fold{fold})")
        _, r_c, _, _ = precision_recall_fscore_support(gts, preds, labels=[0, 1],
                                                       average=None, zero_division=0)
        sdf = {"val": val_df, "test": test_df}[split].reset_index(drop=True)
        per_ex = {}
        for ex in ("squat", "bench"):
            mask = (sdf["exercise"] == ex).values
            if mask.sum(): per_ex[ex] = round(accuracy_score(gts[mask], preds[mask]) * 100, 2)
        fold_res[split] = {
            "acc": round(acc, 2), "precision": round(p, 4),
            "recall": round(r, 4), "f1": round(f1, 4),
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
            "acc_mean_std":                 ms(lambda f: f[split]["acc"]),
            "f1_mean_std":                  ms(lambda f: f[split]["f1"]),
            "class0_wrong_recall_mean_std": ms(lambda f: f[split]["class0_wrong_recall"]),
        }
        for ex in ("squat", "bench"):
            vals = [f[split]["per_exercise_acc"].get(ex) for f in folds
                    if f[split]["per_exercise_acc"].get(ex) is not None]
            if vals:
                out[split][f"{ex}_acc_mean_std"] = [round(float(np.mean(vals)), 2),
                                                    round(float(np.std(vals)), 2)]
    return out


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"=== FROZEN-BACKBONE CV | device={device} | folds={N_FOLDS} | "
             f"img={IMG_SIZE} | backbone=FROZEN ===")

    folds_df = pd.read_csv(FOLDS_CSV)
    log.info("Building image map ...")
    image_map = build_image_map(IMAGE_ROOT)
    log.info(f"  found {len(image_map)} image files")
    raw_pose = load_raw_pose()

    all_folds = []
    for fold in range(N_FOLDS):
        log.info(f"\n================  FOLD {fold}/{N_FOLDS-1}  ================")
        all_folds.append(train_one_fold(fold, folds_df, image_map, raw_pose, device))

    summary = {
        "tag":             TAG,
        "use_pose":        True,
        "frozen_backbone": True,
        "n_folds":         N_FOLDS,
        "img_size":        IMG_SIZE,
        "per_fold":        all_folds,
        "summary":         summarize(all_folds),
    }
    out_path = os.path.join(OUTPUT_DIR, f"cv_summary_{TAG}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    s = summary["summary"]
    log.info("\n==================== FROZEN-BACKBONE CV SUMMARY ====================")
    log.info(f"  TEST acc          : {s['test']['acc_mean_std'][0]:.2f} "
             f"+/- {s['test']['acc_mean_std'][1]:.2f} %")
    log.info(f"  TEST f1           : {s['test']['f1_mean_std'][0]:.3f} "
             f"+/- {s['test']['f1_mean_std'][1]:.3f}")
    log.info(f"  TEST wrong-recall : {s['test']['class0_wrong_recall_mean_std'][0]:.3f} "
             f"+/- {s['test']['class0_wrong_recall_mean_std'][1]:.3f}")
    if "squat_acc_mean_std" in s["test"]:
        sq = s["test"]["squat_acc_mean_std"]
        log.info(f"  TEST squat acc    : {sq[0]:.2f} +/- {sq[1]:.2f} %  "
                 f"<-- hybrid: 76.73 +/- 27.51 | pose-only: 76.96 +/- 16.49")
    if "bench_acc_mean_std" in s["test"]:
        bn = s["test"]["bench_acc_mean_std"]
        log.info(f"  TEST bench acc    : {bn[0]:.2f} +/- {bn[1]:.2f} %  "
                 f"<-- hybrid: 78.68 +/- 9.22  | pose-only: 58.44 +/- 8.10")
    log.info(f"\n  saved {out_path}")
    log.info(f"\n  Compare all three:")
    log.info(f"    python compare_results.py --cv "
             f"--hybrid cv_outputs/cv_summary_hybrid.json "
             f"--baseline cv_outputs/cv_summary_frozen.json")


if __name__ == "__main__":
    main()
