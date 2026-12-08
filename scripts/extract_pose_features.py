"""
extract_pose_features.py
=========================
Consolidated pose-feature extraction for the HYBRID model.

What it does
------------
- Walks ALL FOUR class folders (squat_correct, squat_wrong, bench_correct, bench_wrong).
- For SQUAT folders : YOLOv8-Det crop -> YOLOv8-Pose + MediaPipe  (the squat feature set)
- For BENCH folders : MediaPipe on full image                     (the bench feature set)
- Writes TWO master CSVs keyed by `filename`:
      squat_features.csv   (filename + ~182 squat features)
      bench_features.csv   (filename + ~24  bench features)
- Prints coverage statistics (how many frames got features vs. failed/skipped).

IMPORTANT
---------
- The feature functions below are COPIED VERBATIM from your validated scripts
  (squat_angles_calculate.py and bench_angles_calculate.py). The numbers produced
  here are identical to what those scripts produce — only the orchestration changed.
- The CSVs do NOT contain `label` or `camera_angle`. Those come from matched_images.csv
  at training time, joined on `filename`. The pose CSV only needs the key + features.
- Frames where no person/skeleton is found, or that are filtered by MIN_SHOULDER_LENGTH
  (squat only), are simply ABSENT from the CSV. That is expected. The hybrid model will
  feed a zero vector + pose_valid=0 for those frames, so they are not lost — they just
  fall back to the image branch. Coverage will therefore be < 100%, which is normal.

Install (same as your existing scripts):
    pip install ultralytics mediapipe opencv-python pandas numpy

Run once on your GPU machine, then upload the two output CSVs.
"""

import os
import cv2
import json
import numpy as np
import pandas as pd
from PIL import Image, ExifTags
from ultralytics import YOLO
import mediapipe as mp


# =========================================================
# CONFIG  — edit these four paths, then run.
# =========================================================
SQUAT_FOLDERS = [
    r"C:\final_project\tags_resized\squat_correct",
    r"C:\final_project\tags_resized\squat_wrong",
]
BENCH_FOLDERS = [
    r"C:\final_project\tags_resized\bench_correct",
    r"C:\final_project\tags_resized\bench_wrong",
]

OUTPUT_DIR          = r"C:\final_project\pose_features"
SQUAT_CSV           = "squat_features.csv"
BENCH_CSV           = "bench_features.csv"

MIN_SHOULDER_LENGTH = 0.10     # squat-only filter (same value as your script)
VALID_EXT           = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# Model loading
# =========================================================
print("[i] Loading YOLOv8 detection (yolov8n.pt) ...")
yolo_det  = YOLO("yolov8n.pt")

print("[i] Loading YOLOv8-Pose (yolov8n-pose.pt) ...")
yolo_pose = YOLO("yolov8n-pose.pt")

print("[i] Loading MediaPipe Pose ...")
mp_pose = mp.solutions.pose
POSE = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,
    enable_segmentation=False,
    min_detection_confidence=0.5,
)


# =========================================================
# ===============  SQUAT FEATURE FUNCTIONS  ===============
# (verbatim from squat_angles_calculate.py)
# =========================================================
def fix_rotation(image):
    try:
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        exif    = pil_img._getexif()
        if exif:
            for tag, value in exif.items():
                if tag in ExifTags.TAGS and ExifTags.TAGS[tag] == "Orientation":
                    if value == 3:
                        pil_img = pil_img.rotate(180, expand=True)
                    elif value == 6:
                        pil_img = pil_img.rotate(270, expand=True)
                    elif value == 8:
                        pil_img = pil_img.rotate(90, expand=True)
                    break
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        pass
    h, w = image.shape[:2]
    if w > h:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def crop_largest_person(image):
    results = yolo_det(image, classes=[0], verbose=False)
    if not results or len(results[0].boxes) == 0:
        return None, None

    boxes = results[0].boxes.xyxy.cpu().numpy()
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes]
    x1, y1, x2, y2 = boxes[np.argmax(areas)].astype(int)

    pad  = 30
    h, w = image.shape[:2]
    x1p  = max(0, x1 - pad)
    y1p  = max(0, y1 - pad)
    x2p  = min(w, x2 + pad)
    y2p  = min(h, y2 + pad)

    return image[y1p:y2p, x1p:x2p], (int(x1), int(y1), int(x2), int(y2))


def extract_yolo_keypoints(cropped):
    results = yolo_pose(cropped, verbose=False)

    if not results or results[0].keypoints is None:
        return None, None

    kpts = results[0].keypoints.data.cpu().numpy()
    if len(kpts) == 0:
        return None, None

    kpts = kpts[0]
    h, w = cropped.shape[:2]

    kpts_norm = kpts.copy()
    kpts_norm[:, 0] /= w
    kpts_norm[:, 1] /= h

    names = [
        "nose", "eye_l", "eye_r", "ear_l", "ear_r",
        "shoulder_l", "shoulder_r", "elbow_l", "elbow_r",
        "wrist_l", "wrist_r",
        "hip_l", "hip_r", "knee_l", "knee_r",
        "ankle_l", "ankle_r",
    ]

    kpts_dict = {}
    for i, name in enumerate(names):
        kpts_dict[f"yolo_{name}_x"]    = float(kpts_norm[i][0])
        kpts_dict[f"yolo_{name}_y"]    = float(kpts_norm[i][1])
        kpts_dict[f"yolo_{name}_conf"] = float(kpts_norm[i][2])

    return kpts_dict, kpts_norm


def calculate_yolo_angles(kpts_norm):
    if kpts_norm is None:
        return {}

    def angle_3pts(a, b, c):
        a, b, c = np.array(a[:2]), np.array(b[:2]), np.array(c[:2])
        ba = a - b
        bc = c - b
        cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    kp     = kpts_norm
    angles = {}
    try:
        angles["yolo_angle_knee_left"]      = angle_3pts(kp[11], kp[13], kp[15])
        angles["yolo_angle_knee_right"]     = angle_3pts(kp[12], kp[14], kp[16])
        angles["yolo_angle_hip_left"]       = angle_3pts(kp[5],  kp[11], kp[13])
        angles["yolo_angle_hip_right"]      = angle_3pts(kp[6],  kp[12], kp[14])
        angles["yolo_angle_shoulder_left"]  = angle_3pts(kp[7],  kp[5],  kp[11])
        angles["yolo_angle_shoulder_right"] = angle_3pts(kp[8],  kp[6],  kp[12])

        mid_hip      = (kp[11] + kp[12]) / 2
        mid_shoulder = (kp[5]  + kp[6])  / 2
        mid_ear      = (kp[3]  + kp[4])  / 2
        angles["yolo_angle_spine"]       = angle_3pts(mid_hip, mid_shoulder, mid_ear)
        angles["yolo_squat_depth_ratio"] = float((kp[11][1] + kp[12][1]) / 2 /
                                                 ((kp[13][1] + kp[14][1]) / 2 + 1e-8))
        angles["yolo_knee_symmetry"]     = float(abs(
            angles["yolo_angle_knee_left"] - angles["yolo_angle_knee_right"]))
        angles["yolo_hip_symmetry"]      = float(abs(kp[11][1] - kp[12][1]))

    except Exception as e:
        print(f"  [warn] YOLO angle error: {e}")

    return angles


def mp_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def mp_dist(p1, p2):
    return float(np.linalg.norm(
        np.array([p1.x, p1.y, p1.z]) - np.array([p2.x, p2.y, p2.z])
    ))


def extract_mediapipe_features(lm):
    class P:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    mid_hip      = P((lm[23].x + lm[24].x) / 2, (lm[23].y + lm[24].y) / 2, (lm[23].z + lm[24].z) / 2)
    mid_shoulder = P((lm[11].x + lm[12].x) / 2, (lm[11].y + lm[12].y) / 2, (lm[11].z + lm[12].z) / 2)
    mid_ear      = P((lm[7].x  + lm[8].x)  / 2, (lm[7].y  + lm[8].y)  / 2, (lm[7].z  + lm[8].z)  / 2)

    dx           = mid_shoulder.x - mid_hip.x
    dy           = mid_shoulder.y - mid_hip.y
    forward_lean = float(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-8)))
    avg_hip_y    = (lm[23].y + lm[24].y) / 2
    avg_knee_y   = (lm[25].y + lm[26].y) / 2

    features = {
        "mp_angle_knee_right":    mp_angle(lm[23], lm[25], lm[27]),
        "mp_angle_knee_left":     mp_angle(lm[24], lm[26], lm[28]),
        "mp_angle_hip_right":     mp_angle(lm[11], lm[23], lm[25]),
        "mp_angle_hip_left":      mp_angle(lm[12], lm[24], lm[26]),
        "mp_angle_ankle_right":   mp_angle(lm[25], lm[27], lm[31]),
        "mp_angle_ankle_left":    mp_angle(lm[26], lm[28], lm[32]),
        "mp_angle_spine":         mp_angle(mid_hip, mid_shoulder, mid_ear),
        "mp_angle_back_right":    mp_angle(lm[23], lm[11], lm[7]),
        "mp_angle_back_left":     mp_angle(lm[24], lm[12], lm[8]),
        "mp_forward_lean_deg":    forward_lean,
        "mp_knee_over_toe_right": float(lm[25].x - lm[27].x),
        "mp_knee_over_toe_left":  float(lm[26].x - lm[28].x),
        "mp_knee_valgus_ratio":   float(mp_dist(lm[25], lm[26]) /
                                        (mp_dist(lm[27], lm[28]) + 1e-8)),
        "mp_squat_depth_ratio":   float(avg_hip_y / (avg_knee_y + 1e-8)),
        "mp_hip_symmetry":        float(abs(lm[23].y - lm[24].y)),
        "mp_knee_symmetry":       float(abs(mp_angle(lm[23], lm[25], lm[27]) -
                                            mp_angle(lm[24], lm[26], lm[28]))),
        "mp_length_shoulders":    mp_dist(lm[11], lm[12]),
        "mp_length_knees":        mp_dist(lm[25], lm[26]),
        "mp_length_ankles":       mp_dist(lm[27], lm[28]),
        "mp_length_torso":        mp_dist(lm[11], lm[23]),
        "mp_length_thigh_right":  mp_dist(lm[23], lm[25]),
        "mp_length_thigh_left":   mp_dist(lm[24], lm[26]),
        "mp_length_shin_right":   mp_dist(lm[25], lm[27]),
        "mp_length_shin_left":    mp_dist(lm[26], lm[28]),
    }

    for i, point in enumerate(lm):
        features[f"mp_lm{i:02d}_x"] = float(point.x)
        features[f"mp_lm{i:02d}_y"] = float(point.y)
        features[f"mp_lm{i:02d}_z"] = float(point.z)

    return features


# =========================================================
# ===============  BENCH FEATURE FUNCTIONS  ===============
# (verbatim from bench_angles_calculate.py)
# =========================================================
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def calculate_distance(p1, p2):
    a = np.array([p1.x, p1.y, p1.z])
    b = np.array([p2.x, p2.y, p2.z])
    return float(np.linalg.norm(a - b))


def calculate_elbow_flare(lm):
    right = calculate_angle(lm[23], lm[11], lm[13])
    left  = calculate_angle(lm[24], lm[12], lm[14])
    return float(right), float(left)


def calculate_wrist_alignment(lm):
    right = abs(lm[15].x - lm[13].x)
    left  = abs(lm[16].x - lm[14].x)
    return float(right), float(left)


def calculate_bar_path_symmetry(lm):
    return float(abs(lm[15].y - lm[16].y))


def calculate_arch_back(lm):
    mid_shoulder_y = (lm[11].y + lm[12].y) / 2
    mid_hip_y      = (lm[23].y + lm[24].y) / 2
    return float(abs(mid_shoulder_y - mid_hip_y))


def calculate_foot_stability(lm):
    right = abs(lm[27].y - lm[31].y)
    left  = abs(lm[28].y - lm[32].y)
    return float(right), float(left)


def calculate_shoulder_symmetry(lm):
    return float(abs(lm[11].y - lm[12].y))


def calculate_grip_width(lm):
    wrist_dist    = calculate_distance(lm[15], lm[16])
    shoulder_dist = calculate_distance(lm[11], lm[12])
    return float(wrist_dist / (shoulder_dist + 1e-8))


def calculate_spine_neutral(lm):
    class Point:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    mid_hip      = Point((lm[23].x + lm[24].x) / 2,
                         (lm[23].y + lm[24].y) / 2,
                         (lm[23].z + lm[24].z) / 2)
    mid_shoulder = Point((lm[11].x + lm[12].x) / 2,
                         (lm[11].y + lm[12].y) / 2,
                         (lm[11].z + lm[12].z) / 2)
    mid_ear      = Point((lm[7].x  + lm[8].x)  / 2,
                         (lm[7].y  + lm[8].y)  / 2,
                         (lm[7].z  + lm[8].z)  / 2)
    return calculate_angle(mid_hip, mid_shoulder, mid_ear)


def extract_bench_features(lm):
    """Builds the exact bench `data` dict from bench_angles_calculate.py."""
    elbow_flare_r, elbow_flare_l = calculate_elbow_flare(lm)
    wrist_align_r, wrist_align_l = calculate_wrist_alignment(lm)
    foot_stab_r,   foot_stab_l   = calculate_foot_stability(lm)

    data = {
        "angle_elbow_right":     calculate_angle(lm[11], lm[13], lm[15]),
        "angle_elbow_left":      calculate_angle(lm[12], lm[14], lm[16]),
        "angle_shoulder_right":  calculate_angle(lm[13], lm[11], lm[23]),
        "angle_shoulder_left":   calculate_angle(lm[14], lm[12], lm[24]),
        "elbow_flare_right":     elbow_flare_r,
        "elbow_flare_left":      elbow_flare_l,
        "angle_wrist_right":     calculate_angle(lm[13], lm[15], lm[21]),
        "angle_wrist_left":      calculate_angle(lm[14], lm[16], lm[22]),
        "wrist_alignment_right": wrist_align_r,
        "wrist_alignment_left":  wrist_align_l,
        "grip_width_ratio":      calculate_grip_width(lm),
        "bar_path_symmetry":     calculate_bar_path_symmetry(lm),
        "shoulder_symmetry":     calculate_shoulder_symmetry(lm),
        "angle_spine_neutral":   calculate_spine_neutral(lm),
        "arch_back":             calculate_arch_back(lm),
        "angle_hip_right":       calculate_angle(lm[11], lm[23], lm[25]),
        "angle_hip_left":        calculate_angle(lm[12], lm[24], lm[26]),
        "angle_knee_right":      calculate_angle(lm[23], lm[25], lm[27]),
        "angle_knee_left":       calculate_angle(lm[24], lm[26], lm[28]),
        "foot_stability_right":  foot_stab_r,
        "foot_stability_left":   foot_stab_l,
        "length_shoulders":      calculate_distance(lm[11], lm[12]),
        "length_wrists":         calculate_distance(lm[15], lm[16]),
        "length_upper_arm_right": calculate_distance(lm[11], lm[13]),
        "length_upper_arm_left":  calculate_distance(lm[12], lm[14]),
        "length_forearm_right":   calculate_distance(lm[13], lm[15]),
        "length_forearm_left":    calculate_distance(lm[14], lm[16]),
    }
    return data


# =========================================================
# Per-image processors  (return dict or None)
# =========================================================
def process_squat_image(image_path):
    """Returns (features_dict, reason). features_dict is None on failure."""
    image = cv2.imread(image_path)
    if image is None:
        return None, "unreadable"

    image = fix_rotation(image)

    cropped, bbox = crop_largest_person(image)
    if cropped is None:
        return None, "no_person"

    yolo_kpts_dict, yolo_kpts_norm = extract_yolo_keypoints(cropped)
    yolo_angles = calculate_yolo_angles(yolo_kpts_norm) if yolo_kpts_norm is not None else {}

    cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    mp_result   = POSE.process(cropped_rgb)
    if not mp_result.pose_landmarks:
        return None, "no_pose"

    lm = mp_result.pose_landmarks.landmark
    mp_features = extract_mediapipe_features(lm)

    if mp_features["mp_length_shoulders"] < MIN_SHOULDER_LENGTH:
        return None, "too_small"

    all_features = {}
    all_features.update(mp_features)
    if yolo_kpts_dict:
        all_features.update(yolo_kpts_dict)
    if yolo_angles:
        all_features.update(yolo_angles)

    return all_features, "ok"


def process_bench_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None, "unreadable"

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result    = POSE.process(image_rgb)
    if not result.pose_landmarks:
        return None, "no_pose"

    lm = result.pose_landmarks.landmark
    return extract_bench_features(lm), "ok"


# =========================================================
# Folder runner
# =========================================================
def list_images(folder):
    if not os.path.isdir(folder):
        print(f"  [warn] folder not found, skipping: {folder}")
        return []
    return sorted([f for f in os.listdir(folder)
                   if f.lower().endswith(VALID_EXT)])


def run_group(folders, processor, group_name):
    rows = []
    seen_filenames = set()
    stats = {"total": 0, "ok": 0, "unreadable": 0,
             "no_person": 0, "no_pose": 0, "too_small": 0,
             "duplicate": 0, "error": 0}

    for folder in folders:
        images = list_images(folder)
        print(f"\n[{group_name}] {folder}  ->  {len(images)} images")
        for n, fname in enumerate(images, 1):
            stats["total"] += 1

            if fname in seen_filenames:
                stats["duplicate"] += 1
                continue
            seen_filenames.add(fname)

            path = os.path.join(folder, fname)
            try:
                feats, reason = processor(path)
            except Exception as e:
                stats["error"] += 1
                print(f"    [err] {fname}: {e}")
                continue

            if feats is None:
                stats[reason] = stats.get(reason, 0) + 1
                continue

            row = {"filename": fname}
            row.update(feats)
            rows.append(row)
            stats["ok"] += 1

            if n % 500 == 0:
                print(f"    ... {n}/{len(images)} processed in this folder")

    df = pd.DataFrame(rows)
    # Put `filename` first; keep feature column order stable.
    if "filename" in df.columns:
        cols = ["filename"] + [c for c in df.columns if c != "filename"]
        df = df[cols]
    return df, stats


def print_stats(name, stats, n_cols):
    cov = (100.0 * stats["ok"] / stats["total"]) if stats["total"] else 0.0
    print(f"\n{'='*60}")
    print(f"  {name} SUMMARY")
    print(f"{'='*60}")
    print(f"  total images seen      : {stats['total']}")
    print(f"  features written (ok)  : {stats['ok']}  ({cov:.1f}% coverage)")
    print(f"  feature columns        : {n_cols}")
    print(f"  failed - unreadable    : {stats['unreadable']}")
    print(f"  failed - no person     : {stats['no_person']}")
    print(f"  failed - no pose       : {stats['no_pose']}")
    print(f"  skipped - too small    : {stats['too_small']}")
    print(f"  duplicate filenames    : {stats['duplicate']}")
    print(f"  errors                 : {stats['error']}")
    print(f"{'='*60}")


# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    print("\n########## SQUAT ##########")
    squat_df, squat_stats = run_group(SQUAT_FOLDERS, process_squat_image, "squat")
    squat_out = os.path.join(OUTPUT_DIR, SQUAT_CSV)
    squat_df.to_csv(squat_out, index=False, encoding="utf-8-sig")
    squat_cols = max(0, squat_df.shape[1] - 1)  # minus filename
    print_stats("SQUAT", squat_stats, squat_cols)
    print(f"  saved -> {squat_out}")

    print("\n########## BENCH ##########")
    bench_df, bench_stats = run_group(BENCH_FOLDERS, process_bench_image, "bench")
    bench_out = os.path.join(OUTPUT_DIR, BENCH_CSV)
    bench_df.to_csv(bench_out, index=False, encoding="utf-8-sig")
    bench_cols = max(0, bench_df.shape[1] - 1)
    print_stats("BENCH", bench_stats, bench_cols)
    print(f"  saved -> {bench_out}")

    # Persist a tiny manifest so the exact column lists are recorded.
    manifest = {
        "squat_csv": SQUAT_CSV,
        "bench_csv": BENCH_CSV,
        "squat_feature_count": squat_cols,
        "bench_feature_count": bench_cols,
        "squat_feature_columns": [c for c in squat_df.columns if c != "filename"],
        "bench_feature_columns": [c for c in bench_df.columns if c != "filename"],
        "squat_coverage_pct": (100.0 * squat_stats["ok"] / squat_stats["total"]) if squat_stats["total"] else 0.0,
        "bench_coverage_pct": (100.0 * bench_stats["ok"] / bench_stats["total"]) if bench_stats["total"] else 0.0,
    }
    with open(os.path.join(OUTPUT_DIR, "pose_features_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n[done] Upload these two files for the hybrid:")
    print(f"       {squat_out}")
    print(f"       {bench_out}")
    print("       (and pose_features_manifest.json if you'd like me to verify columns)")
