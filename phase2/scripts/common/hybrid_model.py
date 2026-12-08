"""
hybrid_model.py — verbatim copy of the model classes from scripts/hybrid_cv_training.py
(lines 195-258), plus a hash-verified, memory-only checkpoint loader.

Why a copy and not an import: importing hybrid_cv_training has side effects (makedirs
"cv_outputs", opens hybrid_cv_training.log in append mode). The classes below are
character-for-character the training definition; load_state_dict(strict=True) proves it.
"""
import csv
import hashlib
import io

import torch
import torch.nn as nn
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from .paths import (SQUAT_DIM, BENCH_DIM, MODELS_HYBRID, BASELINE_MANIFEST, PROTECT_ROOT)


# ======== verbatim from hybrid_cv_training.py ========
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
    def __init__(self, use_pose=True, pose_emb=128, head_drop=0.5, pretrained=True):
        super().__init__()
        self.use_pose = use_pose
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        bb = efficientnet_v2_s(weights=weights)
        self.img_dim = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.sq_pose = PoseEncoder(SQUAT_DIM, pose_emb)
        self.bn_pose = PoseEncoder(BENCH_DIM, pose_emb)
        pdim = pose_emb if use_pose else 0
        self.sq_head = FusionHead(self.img_dim, pdim, p=head_drop)
        self.bn_head = FusionHead(self.img_dim, pdim, p=head_drop)

    def forward(self, img, pose, ex_id):
        feat = self.backbone(img)
        B, dev = img.size(0), img.device
        sq, bn = (ex_id == 0), (ex_id == 1)
        sq_idx = torch.nonzero(sq, as_tuple=False).squeeze(1)
        bn_idx = torch.nonzero(bn, as_tuple=False).squeeze(1)
        parts = []
        if sq_idx.numel() > 0:
            pe = self.sq_pose(pose[sq_idx][:, :SQUAT_DIM]) if self.use_pose \
                 else torch.zeros(sq_idx.numel(), 0, device=dev, dtype=feat.dtype)
            parts.append((sq_idx, self.sq_head(feat[sq_idx], pe)))
        if bn_idx.numel() > 0:
            pe = self.bn_pose(pose[bn_idx][:, :BENCH_DIM]) if self.use_pose \
                 else torch.zeros(bn_idx.numel(), 0, device=dev, dtype=feat.dtype)
            parts.append((bn_idx, self.bn_head(feat[bn_idx], pe)))
        ref_dtype = parts[0][1].dtype if parts else feat.dtype
        out = torch.zeros(B, 2, device=dev, dtype=ref_dtype)
        for idx, logits in parts:
            out.index_copy_(0, idx, logits)
        return out
# ======== end verbatim ========


def baseline_hash(path):
    rel = str(path.relative_to(PROTECT_ROOT))
    with open(BASELINE_MANIFEST, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["relpath"] == rel:
                return r["sha256"]
    raise KeyError(f"{rel} not in baseline manifest")


def load_fold(fold, device):
    """Read bytes once, verify SHA-256 against the baseline, torch.load from memory.
    Returns (model.eval(), checkpoint_dict_without_state, sha256)."""
    path = MODELS_HYBRID / f"best_hybrid_fold{fold}.pth"
    raw = path.read_bytes()
    h = hashlib.sha256(raw).hexdigest().upper()
    expect = baseline_hash(path)
    if h != expect:
        raise RuntimeError(f"checkpoint hash mismatch fold{fold}: {h[:16]} != {expect[:16]}")
    ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    model = HybridModel(use_pose=ckpt["use_pose"], pretrained=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k != "model"}
    return model, meta, h
