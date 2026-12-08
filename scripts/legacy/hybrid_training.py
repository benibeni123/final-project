
## python C:\final_project\scripts\hybrid_training.py

"""
hybrid_training.py
==================================================================
Hybrid exercise-form classifier:  EfficientNetV2-S (image branch)
                                 + per-exercise pose-feature MLP (structured branch)

Design (all decisions agreed in planning):
  * Two specialized fusion heads (squat / bench) over ONE shared EfficientNetV2-S backbone.
  * Image input 384x384 (EfficientNetV2-S native — chosen for maximum accuracy).
  * Pose branch = the YOLO+MediaPipe features you already extracted (squat=184, bench=27).
  * Video-GROUPED split read from dataset_split.csv (NO frame leakage across train/val/test).
  * Pose standardized with TRAIN-SPLIT statistics only (per exercise, per feature).
  * Missing-pose frames -> zero pose vector; the IMAGE branch carries them.
  * MODALITY DROPOUT: during training the pose vector is randomly zeroed for a fraction of
    pose-PRESENT frames (both classes). This decorrelates the "zero-pose" state from the label,
    so the model cannot exploit pose-missingness as a shortcut (it correlates with the label
    in this dataset). This is how we honour the "don't leak pose_valid" decision.
  * BUILT-IN ABLATION: set USE_POSE=False to train the identical pipeline image-only on the
    SAME split — that is your honest CNN-only baseline, directly comparable to the hybrid.

Outputs (per run): best/progress checkpoints, training-history plot, val & test confusion
matrices, classification reports, and a JSON of metrics. Test set is touched ONCE at the end.

Install:
    pip install torch torchvision pandas numpy scikit-learn matplotlib seaborn pillow tqdm
==================================================================
"""

import os, json, time, random, argparse, logging
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# =========================================================
# CONFIG  — edit paths, then run.
# =========================================================
IMAGE_ROOT   = r"C:\final_project\tag_image_final"   # root containing the image files (searched recursively)
SPLIT_CSV    = r"C:\final_project\tag_image_final\dataset_split.csv"               # the video-grouped split (from Step 1)
SQUAT_CSV    = r"C:\final_project\tag_image_final\squat_features.csv"              # pose features (keyed by filename)
BENCH_CSV    = r"C:\final_project\tag_image_final\bench_features.csv"

USE_POSE     = True        # <<< ABLATION SWITCH.  True = hybrid.  False = image-only baseline.
IMG_SIZE     = 384
BATCH_SIZE   = 16          # 384px is memory-heavy; raise if your GPU allows
NUM_EPOCHS   = 30
LR           = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.05
POSE_EMB     = 128
MODALITY_DROPOUT = 0.30    # fraction of pose-present TRAIN frames whose pose is zeroed each step
EARLY_STOP_PATIENCE = 7
FREEZE_BACKBONE_EPOCHS = 2 # warm up the heads first, then unfreeze the backbone
NUM_WORKERS  = 4
SEED         = 42
OUTPUT_DIR   = "hybrid_outputs"

SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID = {"squat": 0, "bench": 1}

os.makedirs(OUTPUT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(os.path.join(OUTPUT_DIR, "hybrid_training.log"), encoding="utf-8"),
              logging.StreamHandler()])
log = logging.getLogger(__name__)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# =========================================================
# Build filename -> full path map once (images live anywhere under IMAGE_ROOT)
# =========================================================
def build_image_map(root):
    mp = {}
    for dp, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                mp.setdefault(f, os.path.join(dp, f))
    return mp


# =========================================================
# Pose tables + TRAIN-ONLY standardization
# =========================================================
def load_pose_tables(split_df):
    sq = pd.read_csv(SQUAT_CSV, encoding="utf-8-sig")
    bn = pd.read_csv(BENCH_CSV, encoding="utf-8-sig")
    sq_cols = [c for c in sq.columns if c != "filename"]
    bn_cols = [c for c in bn.columns if c != "filename"]
    assert len(sq_cols) == SQUAT_DIM, f"squat dim {len(sq_cols)} != {SQUAT_DIM}"
    assert len(bn_cols) == BENCH_DIM, f"bench dim {len(bn_cols)} != {BENCH_DIM}"

    sq_map = {r["filename"]: r[sq_cols].to_numpy(dtype=np.float64) for _, r in sq.iterrows()}
    bn_map = {r["filename"]: r[bn_cols].to_numpy(dtype=np.float64) for _, r in bn.iterrows()}

    train = split_df[split_df["split"] == "train"]

    def stats(fmap, files):
        mat = np.array([fmap[f] for f in files if f in fmap], dtype=np.float64)
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0)
        sd[sd < 1e-6] = 1.0
        return mu, sd

    sq_mu, sq_sd = stats(sq_map, train[train.exercise == "squat"]["filename"])
    bn_mu, bn_sd = stats(bn_map, train[train.exercise == "bench"]["filename"])
    assert np.isfinite(sq_mu).all() and np.isfinite(sq_sd).all()
    assert np.isfinite(bn_mu).all() and np.isfinite(bn_sd).all()

    return dict(sq_map=sq_map, bn_map=bn_map,
                sq_mu=sq_mu, sq_sd=sq_sd, bn_mu=bn_mu, bn_sd=bn_sd)


def make_pose_vector(fn, exercise, pt):
    """Returns (padded_vec[float32, POSE_PAD], present[bool])."""
    vec = np.zeros(POSE_PAD, dtype=np.float32)
    if exercise == "squat" and fn in pt["sq_map"]:
        x = (pt["sq_map"][fn] - pt["sq_mu"]) / pt["sq_sd"]
        vec[:SQUAT_DIM] = np.nan_to_num(x, nan=0.0)   # neutral-impute missing YOLO (=mean)
        return vec, True
    if exercise == "bench" and fn in pt["bn_map"]:
        x = (pt["bn_map"][fn] - pt["bn_mu"]) / pt["bn_sd"]
        vec[:BENCH_DIM] = np.nan_to_num(x, nan=0.0)
        return vec, True
    return vec, False


# =========================================================
# Dataset
# =========================================================
class HybridDataset(Dataset):
    def __init__(self, rows, image_map, pose_tables, tfm):
        self.rows = rows.reset_index(drop=True)
        self.image_map = image_map
        self.pt = pose_tables
        self.tfm = tfm
        # precompute pose vectors (cheap; avoids per-epoch recompute)
        self.pose = np.zeros((len(self.rows), POSE_PAD), dtype=np.float32)
        self.present = np.zeros(len(self.rows), dtype=bool)
        for i, r in self.rows.iterrows():
            v, p = make_pose_vector(r["filename"], r["exercise"], pose_tables)
            self.pose[i] = v; self.present[i] = p

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        path = self.image_map.get(r["filename"])
        try:
            img = Image.open(path).convert("RGB") if path else Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        img = self.tfm(img)
        return (img,
                torch.from_numpy(self.pose[idx]),
                torch.tensor(EX2ID[r["exercise"]], dtype=torch.long),
                torch.tensor(bool(self.present[idx])),
                torch.tensor(int(r["label"]), dtype=torch.long))


def build_transforms():
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), norm,
        transforms.RandomErasing(p=0.15),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), norm,
    ])
    return train_tfm, eval_tfm


# =========================================================
# Model
# =========================================================
class PoseEncoder(nn.Module):
    # LayerNorm (not BatchNorm) so it is robust to single-sample sub-batches that occur
    # when a batch happens to contain only one squat or one bench frame after routing.
    def __init__(self, in_dim, out_dim=128, p=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(p),
            nn.Linear(256, out_dim), nn.LayerNorm(out_dim), nn.ReLU(),
        )
    def forward(self, x): return self.net(x)


class FusionHead(nn.Module):
    def __init__(self, img_dim, pose_dim, n_cls=2, p=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim + pose_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(p),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(p * 0.7),
            nn.Linear(256, n_cls),
        )
    def forward(self, img, pose):
        x = torch.cat([img, pose], dim=1) if pose.numel() else img
        return self.net(x)


class HybridModel(nn.Module):
    def __init__(self, use_pose=True, pose_emb=128, pretrained=True):
        super().__init__()
        self.use_pose = use_pose
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        bb = efficientnet_v2_s(weights=weights)
        self.img_dim = bb.classifier[1].in_features  # 1280
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.sq_pose = PoseEncoder(SQUAT_DIM, pose_emb)
        self.bn_pose = PoseEncoder(BENCH_DIM, pose_emb)
        pdim = pose_emb if use_pose else 0
        self.sq_head = FusionHead(self.img_dim, pdim)
        self.bn_head = FusionHead(self.img_dim, pdim)

    def set_backbone_trainable(self, flag):
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def forward(self, img, pose, ex_id):
        feat = self.backbone(img)
        B, dev = img.size(0), img.device
        sq, bn = (ex_id == 0), (ex_id == 1)

        # Compute each exercise's logits, then scatter by index. We allocate `out` to MATCH
        # the head output dtype (float16 under autocast on CUDA, float32 on CPU) so the
        # index_copy_ assignment never hits a dtype mismatch.
        sq_idx = torch.nonzero(sq, as_tuple=False).squeeze(1)
        bn_idx = torch.nonzero(bn, as_tuple=False).squeeze(1)

        parts = []
        if sq_idx.numel() > 0:
            pe = self.sq_pose(pose[sq_idx][:, :SQUAT_DIM]) if self.use_pose \
                 else torch.zeros(sq_idx.numel(), 0, device=dev, dtype=feat.dtype)
            parts.append(self.sq_head(feat[sq_idx], pe))
        if bn_idx.numel() > 0:
            pe = self.bn_pose(pose[bn_idx][:, :BENCH_DIM]) if self.use_pose \
                 else torch.zeros(bn_idx.numel(), 0, device=dev, dtype=feat.dtype)
            parts.append(self.bn_head(feat[bn_idx], pe))

        ref_dtype = parts[0].dtype if parts else feat.dtype
        out = torch.zeros(B, 2, device=dev, dtype=ref_dtype)
        if sq_idx.numel() > 0:
            out.index_copy_(0, sq_idx, parts[0])
        if bn_idx.numel() > 0:
            out.index_copy_(0, bn_idx, parts[-1])
        return out


# =========================================================
# Train / eval
# =========================================================
def apply_modality_dropout(pose, present, p):
    """Zero the pose vector for a random fraction of pose-PRESENT samples (train only)."""
    if p <= 0:
        return pose
    mask = present.clone()
    drop = (torch.rand(pose.size(0), device=pose.device) < p) & present
    pose = pose.clone()
    pose[drop] = 0.0
    return pose


def run_epoch(model, loader, criterion, optimizer, device, scaler, train, mod_dropout):
    model.train() if train else model.eval()
    tot_loss, preds, gts = 0.0, [], []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for img, pose, ex, present, y in loader:
            img, pose, ex, y = img.to(device), pose.to(device), ex.to(device), y.to(device)
            present = present.to(device)
            if train and model.use_pose:
                pose = apply_modality_dropout(pose, present, mod_dropout)
            if train:
                optimizer.zero_grad()
            with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu",
                                dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(img, pose, ex)
                loss = criterion(out, y)
            if train:
                if scaler:
                    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); optimizer.step()
            tot_loss += loss.item() * img.size(0)
            preds.extend(out.argmax(1).cpu().numpy()); gts.extend(y.cpu().numpy())
    n = len(loader.dataset)
    return tot_loss / n, accuracy_score(gts, preds) * 100, np.array(gts), np.array(preds)


def plot_history(hist, path):
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].plot(ep, hist["train_loss"], "o-", label="Train Loss")
    ax[0].plot(ep, hist["val_loss"], "s-", label="Val Loss")
    ax[0].set_title("Training and Validation Loss"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
    ax[0].legend(); ax[0].grid(True)
    ax[1].plot(ep, hist["train_acc"], "o-", label="Train Accuracy")
    ax[1].plot(ep, hist["val_acc"], "s-", label="Val Accuracy")
    ax[1].set_title("Training and Validation Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Accuracy (%)")
    ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def save_confusion(gts, preds, path, title):
    cm = confusion_matrix(gts, preds, labels=[0, 1])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title); plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    return cm


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = "hybrid" if USE_POSE else "imageonly"
    log.info(f"=== RUN: {tag} | device={device} | img={IMG_SIZE} | pose={USE_POSE} ===")

    split_df = pd.read_csv(SPLIT_CSV)
    log.info("Building image map ...")
    image_map = build_image_map(IMAGE_ROOT)
    log.info(f"  found {len(image_map)} image files under {IMAGE_ROOT}")

    pose_tables = load_pose_tables(split_df) if USE_POSE else None

    train_tfm, eval_tfm = build_transforms()
    # pose_tables can be None in image-only mode; make a dummy so Dataset code path is uniform
    pt = pose_tables if pose_tables else dict(
        sq_map={}, bn_map={}, sq_mu=np.zeros(SQUAT_DIM), sq_sd=np.ones(SQUAT_DIM),
        bn_mu=np.zeros(BENCH_DIM), bn_sd=np.ones(BENCH_DIM))

    rows = {s: split_df[split_df.split == s] for s in ("train", "val", "test")}
    ds = {
        "train": HybridDataset(rows["train"], image_map, pt, train_tfm),
        "val":   HybridDataset(rows["val"],   image_map, pt, eval_tfm),
        "test":  HybridDataset(rows["test"],  image_map, pt, eval_tfm),
    }
    dl = {k: DataLoader(v, batch_size=BATCH_SIZE, shuffle=(k == "train"),
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
                        drop_last=(k == "train"))
          for k, v in ds.items()}
    for k in ds:
        log.info(f"  {k}: {len(ds[k])} frames")

    # class weights from TRAIN split
    cls = rows["train"]["label"].values
    counts = np.bincount(cls, minlength=2)
    cw = counts.sum() / (2 * np.maximum(counts, 1))
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)
    log.info(f"  class counts(train)={counts.tolist()}  weights={cw.round(3).tolist()}")

    model = HybridModel(use_pose=USE_POSE, pose_emb=POSE_EMB, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_val, best_state, patience = 0.0, None, 0

    for epoch in range(1, NUM_EPOCHS + 1):
        # staged unfreeze
        model.set_backbone_trainable(epoch > FREEZE_BACKBONE_EPOCHS)

        tl, ta, _, _ = run_epoch(model, dl["train"], criterion, optimizer, device, scaler,
                                 train=True, mod_dropout=MODALITY_DROPOUT)
        vl, va, vg, vp = run_epoch(model, dl["val"], criterion, optimizer, device, scaler,
                                   train=False, mod_dropout=0.0)
        scheduler.step(vl)
        for k, val in zip(hist, (tl, ta, vl, va)):
            hist[k].append(val)
        log.info(f"Epoch {epoch:02d}/{NUM_EPOCHS} | Train Loss {tl:.4f} Acc {ta:.2f} "
                 f"| Val Loss {vl:.4f} Acc {va:.2f}")

        # checkpoints
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "val_acc": va, "hist": hist},
                   os.path.join(OUTPUT_DIR, f"progress_{tag}.pth"))
        if va > best_val:
            best_val, best_state, patience = va, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
            torch.save({"epoch": epoch, "model": model.state_dict(), "val_acc": va},
                       os.path.join(OUTPUT_DIR, f"best_{tag}.pth"))
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                log.info(f"Early stopping at epoch {epoch} (best val acc {best_val:.2f})")
                break

    plot_history(hist, os.path.join(OUTPUT_DIR, f"training_history_{tag}.png"))

    # ---- restore best, evaluate on VAL then TEST (test touched once) ----
    if best_state:
        model.load_state_dict(best_state)
    results = {"tag": tag, "use_pose": USE_POSE, "img_size": IMG_SIZE,
               "best_val_acc": best_val, "epochs_run": len(hist["train_loss"])}

    for split_name in ("val", "test"):
        _, acc, gts, preds = run_epoch(model, dl[split_name], criterion, optimizer, device,
                                       scaler, train=False, mod_dropout=0.0)
        p, r, f1, _ = precision_recall_fscore_support(gts, preds, average="weighted", zero_division=0)
        cm = save_confusion(gts, preds,
                            os.path.join(OUTPUT_DIR, f"{split_name}_confusion_{tag}.png"),
                            f"Confusion Matrix ({split_name}, {tag})")
        rep = classification_report(gts, preds, zero_division=0)
        log.info(f"[{split_name}] acc={acc:.2f} P={p:.3f} R={r:.3f} F1={f1:.3f}\n{rep}")

        # per-exercise breakdown on this split
        srows = rows[split_name].reset_index(drop=True)
        per_ex = {}
        for ex in ("squat", "bench"):
            mask = (srows["exercise"] == ex).values
            if mask.sum():
                per_ex[ex] = round(accuracy_score(gts[mask], preds[mask]) * 100, 2)
        results[split_name] = {"acc": round(acc, 2), "precision": round(p, 4),
                               "recall": round(r, 4), "f1": round(f1, 4),
                               "confusion_matrix": cm.tolist(), "per_exercise_acc": per_ex}
        log.info(f"[{split_name}] per-exercise acc: {per_ex}")

    with open(os.path.join(OUTPUT_DIR, f"results_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    log.info(f"Saved results_{tag}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-only", action="store_true",
                        help="Run the ablation (image branch only) on the same split.")
    args = parser.parse_args()
    if args.image_only:
        USE_POSE = False
    main()