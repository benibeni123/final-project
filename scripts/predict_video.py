"""
predict_video.py
==================================================================
Demo: load a video, run the hybrid model frame-by-frame, overlay
form-quality predictions as a screen-recording demo.

Usage:
    python C:\\final_project\\scripts\\predict_video.py \\
        --video  path\\to\\athlete.mp4 \\
        --exercise squat          # or bench

    python C:\\final_project\\scripts\\predict_video.py \\
        --video  path\\to\\bench.mp4 \\
        --exercise bench \\
        --fold 2                  # use single fold instead of ensemble

Output:
    <video_name>_predicted.mp4  (same directory as input)

Key design decisions:
- Ensemble over ALL 5 fold checkpoints by default (--fold N for a single fold).
  Each fold has its own pose standardizer; logits are averaged before softmax.
- Feature extraction is IDENTICAL to extract_pose_features.py:
    squat  -> YOLO detection crop -> YOLO-Pose keypoints + MediaPipe on crop
    bench  -> MediaPipe on full frame
  Feature column order is read from each checkpoint's pose_standardizer.
- Predictions are smoothed over a rolling window (--smooth, default 30 frames)
  to prevent flickering on transition frames.
- When pose extraction fails, the pose vector is zeroed (image branch takes over,
  same as training with modality dropout).
- Overlay: coloured border (green=correct / red=wrong), confidence %, skeleton.

Install:
    pip install torch torchvision ultralytics mediapipe opencv-python pillow numpy
==================================================================
"""

import os, sys, argparse, collections
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
import mediapipe as mp
from ultralytics import YOLO


# =========================================================
# CONFIG
# =========================================================
MODEL_DIR     = r"C:\final_project\cv_outputs"
TAG           = "hybrid"
N_FOLDS       = 5
IMG_SIZE      = 384
SMOOTH_FRAMES = 30      # rolling-average window (frames)
SQUAT_DIM, BENCH_DIM = 184, 27
POSE_PAD = max(SQUAT_DIM, BENCH_DIM)
EX2ID    = {"squat": 0, "bench": 1}

MIN_SHOULDER_LENGTH = 0.10   # same filter as training

# MediaPipe landmark indices used for skeleton overlay
SKELETON_CONNECTIONS = [
    (11, 12),               # shoulders
    (11, 13), (13, 15),     # left arm
    (12, 14), (14, 16),     # right arm
    (11, 23), (12, 24),     # torso sides
    (23, 24),               # hips
    (23, 25), (25, 27),     # left leg
    (24, 26), (26, 28),     # right leg
    (27, 31), (28, 32),     # feet
]
KEY_JOINTS = {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32}


# =========================================================
# Model architecture (identical to hybrid_cv_training.py)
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
    def forward(self, img_feat, pose_feat):
        return self.net(torch.cat([img_feat, pose_feat], dim=1))


class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        bb = efficientnet_v2_s(weights=None)   # weights loaded from checkpoint
        self.img_dim = bb.classifier[1].in_features
        bb.classifier = nn.Identity()
        self.backbone = bb
        self.sq_pose = PoseEncoder(SQUAT_DIM, 128)
        self.bn_pose = PoseEncoder(BENCH_DIM, 128)
        self.sq_head = FusionHead(self.img_dim, 128)
        self.bn_head = FusionHead(self.img_dim, 128)

    def forward(self, img, pose, ex_id):
        feat = self.backbone(img)
        B, dev = img.size(0), img.device
        sq_idx = torch.nonzero(ex_id == 0, as_tuple=False).squeeze(1)
        bn_idx = torch.nonzero(ex_id == 1, as_tuple=False).squeeze(1)
        parts  = []
        if sq_idx.numel() > 0:
            parts.append((sq_idx, self.sq_head(feat[sq_idx],
                                               self.sq_pose(pose[sq_idx, :SQUAT_DIM]))))
        if bn_idx.numel() > 0:
            parts.append((bn_idx, self.bn_head(feat[bn_idx],
                                               self.bn_pose(pose[bn_idx, :BENCH_DIM]))))
        ref_dtype = parts[0][1].dtype if parts else feat.dtype
        out = torch.zeros(B, 2, device=dev, dtype=ref_dtype)
        for idx, logits in parts:
            out.index_copy_(0, idx, logits)
        return out


# =========================================================
# Load checkpoints
# =========================================================
def load_models(model_dir, tag, folds, device):
    """Return list of (model, standardizer_dict) for each fold."""
    loaded = []
    for fold in folds:
        path = os.path.join(model_dir, f"best_{tag}_fold{fold}.pth")
        if not os.path.exists(path):
            sys.exit(f"[error] checkpoint not found: {path}")
        ckpt = torch.load(path, map_location=device)
        model = HybridModel().to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        std = ckpt["pose_standardizer"]
        loaded.append((model, {
            "sq_mu":      np.array(std["sq_mu"],      dtype=np.float32),
            "sq_sd":      np.array(std["sq_sd"],      dtype=np.float32),
            "bn_mu":      np.array(std["bn_mu"],      dtype=np.float32),
            "bn_sd":      np.array(std["bn_sd"],      dtype=np.float32),
            "squat_cols": std["squat_cols"],
            "bench_cols": std["bench_cols"],
        }))
        print(f"  loaded fold {fold}  (best_val_acc={ckpt.get('best_val_acc', '?'):.2f})")
    return loaded


# =========================================================
# Feature extraction  (verbatim logic from extract_pose_features.py)
# =========================================================
def _mp_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _mp_dist(p1, p2):
    return float(np.linalg.norm(
        np.array([p1.x, p1.y, p1.z]) - np.array([p2.x, p2.y, p2.z])))


def extract_mediapipe_squat_features(lm):
    class P:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    mid_hip      = P((lm[23].x+lm[24].x)/2, (lm[23].y+lm[24].y)/2, (lm[23].z+lm[24].z)/2)
    mid_shoulder = P((lm[11].x+lm[12].x)/2, (lm[11].y+lm[12].y)/2, (lm[11].z+lm[12].z)/2)
    mid_ear      = P((lm[7].x +lm[8].x) /2, (lm[7].y +lm[8].y) /2, (lm[7].z +lm[8].z) /2)
    dx           = mid_shoulder.x - mid_hip.x
    dy           = mid_shoulder.y - mid_hip.y
    forward_lean = float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-8)))
    avg_hip_y    = (lm[23].y + lm[24].y) / 2
    avg_knee_y   = (lm[25].y + lm[26].y) / 2
    features = {
        "mp_angle_knee_right":    _mp_angle(lm[23], lm[25], lm[27]),
        "mp_angle_knee_left":     _mp_angle(lm[24], lm[26], lm[28]),
        "mp_angle_hip_right":     _mp_angle(lm[11], lm[23], lm[25]),
        "mp_angle_hip_left":      _mp_angle(lm[12], lm[24], lm[26]),
        "mp_angle_ankle_right":   _mp_angle(lm[25], lm[27], lm[31]),
        "mp_angle_ankle_left":    _mp_angle(lm[26], lm[28], lm[32]),
        "mp_angle_spine":         _mp_angle(mid_hip, mid_shoulder, mid_ear),
        "mp_angle_back_right":    _mp_angle(lm[23], lm[11], lm[7]),
        "mp_angle_back_left":     _mp_angle(lm[24], lm[12], lm[8]),
        "mp_forward_lean_deg":    forward_lean,
        "mp_knee_over_toe_right": float(lm[25].x - lm[27].x),
        "mp_knee_over_toe_left":  float(lm[26].x - lm[28].x),
        "mp_knee_valgus_ratio":   float(_mp_dist(lm[25], lm[26]) /
                                        (_mp_dist(lm[27], lm[28]) + 1e-8)),
        "mp_squat_depth_ratio":   float(avg_hip_y / (avg_knee_y + 1e-8)),
        "mp_hip_symmetry":        float(abs(lm[23].y - lm[24].y)),
        "mp_knee_symmetry":       float(abs(_mp_angle(lm[23], lm[25], lm[27]) -
                                            _mp_angle(lm[24], lm[26], lm[28]))),
        "mp_length_shoulders":    _mp_dist(lm[11], lm[12]),
        "mp_length_knees":        _mp_dist(lm[25], lm[26]),
        "mp_length_ankles":       _mp_dist(lm[27], lm[28]),
        "mp_length_torso":        _mp_dist(lm[11], lm[23]),
        "mp_length_thigh_right":  _mp_dist(lm[23], lm[25]),
        "mp_length_thigh_left":   _mp_dist(lm[24], lm[26]),
        "mp_length_shin_right":   _mp_dist(lm[25], lm[27]),
        "mp_length_shin_left":    _mp_dist(lm[26], lm[28]),
    }
    for i, point in enumerate(lm):
        features[f"mp_lm{i:02d}_x"] = float(point.x)
        features[f"mp_lm{i:02d}_y"] = float(point.y)
        features[f"mp_lm{i:02d}_z"] = float(point.z)
    return features


def extract_bench_features(lm):
    def ang(a, b, c):
        return float(np.degrees(np.arccos(np.clip(
            np.dot(np.array([a.x,a.y,a.z])-np.array([b.x,b.y,b.z]),
                   np.array([c.x,c.y,c.z])-np.array([b.x,b.y,b.z])) /
            (np.linalg.norm(np.array([a.x,a.y,a.z])-np.array([b.x,b.y,b.z])) *
             np.linalg.norm(np.array([c.x,c.y,c.z])-np.array([b.x,b.y,b.z])) + 1e-8),
            -1.0, 1.0))))
    def dist(p, q):
        return float(np.linalg.norm(np.array([p.x,p.y,p.z])-np.array([q.x,q.y,q.z])))
    class P:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    mid_hip      = P((lm[23].x+lm[24].x)/2,(lm[23].y+lm[24].y)/2,(lm[23].z+lm[24].z)/2)
    mid_shoulder = P((lm[11].x+lm[12].x)/2,(lm[11].y+lm[12].y)/2,(lm[11].z+lm[12].z)/2)
    mid_ear      = P((lm[7].x +lm[8].x) /2,(lm[7].y +lm[8].y) /2,(lm[7].z +lm[8].z) /2)
    return {
        "angle_elbow_right":      ang(lm[11], lm[13], lm[15]),
        "angle_elbow_left":       ang(lm[12], lm[14], lm[16]),
        "angle_shoulder_right":   ang(lm[13], lm[11], lm[23]),
        "angle_shoulder_left":    ang(lm[14], lm[12], lm[24]),
        "elbow_flare_right":      ang(lm[23], lm[11], lm[13]),
        "elbow_flare_left":       ang(lm[24], lm[12], lm[14]),
        "angle_wrist_right":      ang(lm[13], lm[15], lm[21]),
        "angle_wrist_left":       ang(lm[14], lm[16], lm[22]),
        "wrist_alignment_right":  float(abs(lm[15].x - lm[13].x)),
        "wrist_alignment_left":   float(abs(lm[16].x - lm[14].x)),
        "grip_width_ratio":       float(dist(lm[15],lm[16]) / (dist(lm[11],lm[12]) + 1e-8)),
        "bar_path_symmetry":      float(abs(lm[15].y - lm[16].y)),
        "shoulder_symmetry":      float(abs(lm[11].y - lm[12].y)),
        "angle_spine_neutral":    ang(mid_hip, mid_shoulder, mid_ear),
        "arch_back":              float(abs((lm[11].y+lm[12].y)/2 - (lm[23].y+lm[24].y)/2)),
        "angle_hip_right":        ang(lm[11], lm[23], lm[25]),
        "angle_hip_left":         ang(lm[12], lm[24], lm[26]),
        "angle_knee_right":       ang(lm[23], lm[25], lm[27]),
        "angle_knee_left":        ang(lm[24], lm[26], lm[28]),
        "foot_stability_right":   float(abs(lm[27].y - lm[31].y)),
        "foot_stability_left":    float(abs(lm[28].y - lm[32].y)),
        "length_shoulders":       dist(lm[11], lm[12]),
        "length_wrists":          dist(lm[15], lm[16]),
        "length_upper_arm_right": dist(lm[11], lm[13]),
        "length_upper_arm_left":  dist(lm[12], lm[14]),
        "length_forearm_right":   dist(lm[13], lm[15]),
        "length_forearm_left":    dist(lm[14], lm[16]),
    }


def crop_largest_person(frame, yolo_det):
    results = yolo_det(frame, classes=[0], verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None, None
    boxes = results[0].boxes.xyxy.cpu().numpy()
    areas = [(x2-x1)*(y2-y1) for x1,y1,x2,y2 in boxes]
    x1,y1,x2,y2 = boxes[np.argmax(areas)].astype(int)
    pad = 30
    h, w = frame.shape[:2]
    x1p, y1p = max(0,x1-pad), max(0,y1-pad)
    x2p, y2p = min(w,x2+pad), min(h,y2+pad)
    return frame[y1p:y2p, x1p:x2p], (x1p, y1p, x2p, y2p)


def extract_yolo_keypoints(crop, yolo_pose):
    results = yolo_pose(crop, verbose=False)
    if not results or results[0].keypoints is None:
        return None, None
    kpts = results[0].keypoints.data.cpu().numpy()
    if len(kpts) == 0:
        return None, None
    kpts = kpts[0]
    h, w = crop.shape[:2]
    kn = kpts.copy(); kn[:,0] /= w; kn[:,1] /= h
    names = ["nose","eye_l","eye_r","ear_l","ear_r",
             "shoulder_l","shoulder_r","elbow_l","elbow_r",
             "wrist_l","wrist_r","hip_l","hip_r",
             "knee_l","knee_r","ankle_l","ankle_r"]
    d = {}
    for i, name in enumerate(names):
        d[f"yolo_{name}_x"]    = float(kn[i][0])
        d[f"yolo_{name}_y"]    = float(kn[i][1])
        d[f"yolo_{name}_conf"] = float(kn[i][2])
    return d, kn


def calc_yolo_angles(kn):
    if kn is None: return {}
    def a3(a,b,c):
        ba,bc = np.array(a[:2])-np.array(b[:2]), np.array(c[:2])-np.array(b[:2])
        cos = np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc)+1e-8)
        return float(np.degrees(np.arccos(np.clip(cos,-1.0,1.0))))
    try:
        mh = (kn[11]+kn[12])/2; ms = (kn[5]+kn[6])/2; me = (kn[3]+kn[4])/2
        return {
            "yolo_angle_knee_left":      a3(kn[11],kn[13],kn[15]),
            "yolo_angle_knee_right":     a3(kn[12],kn[14],kn[16]),
            "yolo_angle_hip_left":       a3(kn[5], kn[11],kn[13]),
            "yolo_angle_hip_right":      a3(kn[6], kn[12],kn[14]),
            "yolo_angle_shoulder_left":  a3(kn[7], kn[5], kn[11]),
            "yolo_angle_shoulder_right": a3(kn[8], kn[6], kn[12]),
            "yolo_angle_spine":          a3(mh,ms,me),
            "yolo_squat_depth_ratio":    float((kn[11][1]+kn[12][1])/2/
                                               ((kn[13][1]+kn[14][1])/2+1e-8)),
            "yolo_knee_symmetry":        float(abs(a3(kn[11],kn[13],kn[15]) -
                                                   a3(kn[12],kn[14],kn[16]))),
            "yolo_hip_symmetry":         float(abs(kn[11][1]-kn[12][1])),
        }
    except Exception:
        return {}


# =========================================================
# Pose vector assembly
# =========================================================
def make_pose_vector(features_dict, exercise, std):
    """Build standardised POSE_PAD-length vector from raw feature dict."""
    vec = np.zeros(POSE_PAD, dtype=np.float32)
    if not features_dict:
        return vec
    if exercise == "squat":
        cols, mu, sd = std["squat_cols"], std["sq_mu"], std["sq_sd"]
        dim = SQUAT_DIM
    else:
        cols, mu, sd = std["bench_cols"], std["bn_mu"], std["bn_sd"]
        dim = BENCH_DIM
    for i, col in enumerate(cols):
        if col in features_dict:
            vec[i] = np.nan_to_num((features_dict[col] - mu[i]) / sd[i], nan=0.0)
    return vec


# =========================================================
# Overlay drawing
# =========================================================
COLOR = {1: (50, 200, 50), 0: (50, 50, 220)}   # green=correct, red=wrong (BGR)
LABEL = {1: "CORRECT FORM", 0: "WRONG FORM"}


def draw_border(frame, label, thickness=12):
    h, w = frame.shape[:2]
    c = COLOR[label]
    cv2.rectangle(frame, (0,0), (w-1,h-1), c, thickness)


def draw_panel(frame, exercise, label, conf, n_models, pose_ok):
    h, w = frame.shape[:2]
    c = COLOR[label]
    panel_h = 80
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h-panel_h), (w, h), (20,20,20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    ex_str   = exercise.upper()
    lab_str  = LABEL[label]
    conf_str = f"{conf*100:.1f}%"
    src_str  = f"ensemble x{n_models}" if n_models > 1 else f"fold {n_models}"
    pose_str = "pose+img" if pose_ok else "img only"
    cv2.putText(frame, f"{ex_str}  |  {lab_str}  {conf_str}",
                (16, h-panel_h+34), cv2.FONT_HERSHEY_DUPLEX, 0.9, c, 2, cv2.LINE_AA)
    cv2.putText(frame, f"{src_str}  |  {pose_str}",
                (16, h-panel_h+62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180,180,180), 1, cv2.LINE_AA)


def draw_skeleton(frame, lm, bbox=None):
    """Draw skeleton. bbox=(x1,y1,x2,y2) remaps from crop coords to full frame."""
    h, w = frame.shape[:2]
    pts = {}
    for i, p in enumerate(lm):
        if bbox is not None:
            x1,y1,x2,y2 = bbox
            cw, ch = x2-x1, y2-y1
            fx, fy = int(x1 + p.x*cw), int(y1 + p.y*ch)
        else:
            fx, fy = int(p.x*w), int(p.y*h)
        pts[i] = (fx, fy)
    for a, b in SKELETON_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (255,255,255), 2, cv2.LINE_AA)
    for i in KEY_JOINTS:
        if i in pts:
            cv2.circle(frame, pts[i], 5, (0,255,255), -1, cv2.LINE_AA)


# =========================================================
# Inference
# =========================================================
eval_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])


@torch.no_grad()
def infer(frame_bgr, exercise, features_dict, models_stds, device):
    """
    Returns (pred_label, confidence, averaged over ensemble).
    pred_label: 1=correct, 0=wrong.
    """
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_t   = eval_tfm(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
    ex_t    = torch.tensor([EX2ID[exercise]], dtype=torch.long, device=device)

    logits_sum = None
    for model, std in models_stds:
        pose_vec = make_pose_vector(features_dict, exercise, std)
        pose_t   = torch.tensor(pose_vec).unsqueeze(0).to(device)
        logits   = model(img_t, pose_t, ex_t).float()
        logits_sum = logits if logits_sum is None else logits_sum + logits

    probs = F.softmax(logits_sum / len(models_stds), dim=1)[0].cpu().numpy()
    pred  = int(probs.argmax())
    return pred, float(probs[pred])


# =========================================================
# Main
# =========================================================
def main():
    ap = argparse.ArgumentParser(description="Exercise form demo — overlay predictions on video")
    ap.add_argument("--video",    required=True, help="Input video path")
    ap.add_argument("--exercise", required=True, choices=["squat","bench"])
    ap.add_argument("--model-dir",default=MODEL_DIR)
    ap.add_argument("--tag",      default=TAG, help="Checkpoint tag (default: hybrid)")
    ap.add_argument("--fold",     type=int, default=None,
                    help="Use single fold instead of ensemble (0-4)")
    ap.add_argument("--smooth",   type=int, default=SMOOTH_FRAMES,
                    help="Rolling-average window in frames (default: 30)")
    ap.add_argument("--no-skeleton", action="store_true")
    ap.add_argument("--output",   default=None, help="Output video path (default: auto)")
    args = ap.parse_args()

    folds = [args.fold] if args.fold is not None else list(range(N_FOLDS))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- output path ----
    if args.output:
        out_path = args.output
    else:
        base, ext = os.path.splitext(args.video)
        out_path = base + "_predicted.mp4"

    print(f"\n=== predict_video.py ===")
    print(f"  video    : {args.video}")
    print(f"  exercise : {args.exercise}")
    print(f"  device   : {device}")
    print(f"  folds    : {folds}  ({'ensemble' if len(folds)>1 else 'single fold'})")
    print(f"  smooth   : {args.smooth} frames")
    print(f"  output   : {out_path}")

    # ---- load models ----
    print("\nLoading checkpoints ...")
    models_stds = load_models(args.model_dir, args.tag, folds, device)

    # ---- pose extractors ----
    print("Loading MediaPipe Pose ...")
    mp_pose_obj = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    yolo_det = yolo_pose = None
    if args.exercise == "squat":
        print("Loading YOLOv8 detection ...")
        yolo_det  = YOLO("yolov8n.pt")
        print("Loading YOLOv8-Pose ...")
        yolo_pose = YOLO("yolov8n-pose.pt")

    # ---- open video ----
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"[error] cannot open video: {args.video}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fw   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nVideo: {fw}x{fh}  {fps:.1f}fps  {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (fw, fh))

    # ---- rolling buffer for smoothing ----
    prob_buffer = collections.deque(maxlen=args.smooth)

    n_correct = n_wrong = n_no_pose = n_processed = 0

    print("\nProcessing frames ...")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_processed += 1

        features_dict = None
        mp_lm         = None   # landmarks for skeleton drawing
        crop_bbox     = None   # (x1,y1,x2,y2) if squat crop was used

        # ---- feature extraction ----
        try:
            if args.exercise == "squat":
                crop, crop_bbox = crop_largest_person(frame, yolo_det)
                if crop is not None:
                    yolo_kpts, yolo_kn = extract_yolo_keypoints(crop, yolo_pose)
                    yolo_angles        = calc_yolo_angles(yolo_kn)
                    crop_rgb           = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    mp_result          = mp_pose_obj.process(crop_rgb)
                    if mp_result.pose_landmarks:
                        lm = mp_result.pose_landmarks.landmark
                        mp_feats = extract_mediapipe_squat_features(lm)
                        if mp_feats["mp_length_shoulders"] >= MIN_SHOULDER_LENGTH:
                            features_dict = {**mp_feats}
                            if yolo_kpts:   features_dict.update(yolo_kpts)
                            if yolo_angles: features_dict.update(yolo_angles)
                            mp_lm = lm
            else:  # bench
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_result = mp_pose_obj.process(frame_rgb)
                if mp_result.pose_landmarks:
                    lm            = mp_result.pose_landmarks.landmark
                    features_dict = extract_bench_features(lm)
                    mp_lm         = lm
        except Exception as e:
            pass   # feature extraction failed; model falls back to image branch

        if features_dict is None:
            n_no_pose += 1

        # ---- inference ----
        pred, conf = infer(frame, args.exercise, features_dict, models_stds, device)

        # ---- smooth ----
        prob_buffer.append(conf if pred == 1 else 1.0 - conf)
        smooth_prob = float(np.mean(prob_buffer))
        smooth_pred = 1 if smooth_prob >= 0.5 else 0
        smooth_conf = smooth_prob if smooth_pred == 1 else 1.0 - smooth_prob

        if smooth_pred == 1: n_correct += 1
        else:                n_wrong   += 1

        # ---- overlay ----
        draw_border(frame, smooth_pred)
        if not args.no_skeleton and mp_lm is not None:
            draw_skeleton(frame, mp_lm, bbox=crop_bbox)
        draw_panel(frame, args.exercise, smooth_pred, smooth_conf,
                   len(folds), features_dict is not None)

        writer.write(frame)

        if n_processed % 100 == 0:
            pct = 100 * n_processed / max(total_frames, 1)
            print(f"  {n_processed}/{total_frames} ({pct:.0f}%)  "
                  f"correct={n_correct}  wrong={n_wrong}  no_pose={n_no_pose}")

    cap.release()
    writer.release()
    mp_pose_obj.close()

    total = n_correct + n_wrong
    print(f"\n==================== DONE ====================")
    print(f"  frames processed : {n_processed}")
    print(f"  correct form     : {n_correct}  ({100*n_correct/max(total,1):.1f}%)")
    print(f"  wrong form       : {n_wrong}   ({100*n_wrong/max(total,1):.1f}%)")
    print(f"  no-pose frames   : {n_no_pose}  (image branch only)")
    print(f"  output saved to  : {out_path}")


if __name__ == "__main__":
    main()
