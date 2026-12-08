"""
pose_train_pipeline.py — the ORIGINAL training-time pose extraction, reconstructed for Phase 2.

Feature functions and per-image logic are copied VERBATIM from scripts/extract_pose_features.py
(lines 89-432). Only three mechanical changes, none touching the numbers:
  1. images are passed as decoded BGR arrays instead of a path given to cv2.imread
     (callers decode with cv2.imdecode(..., IMREAD_COLOR) == cv2.imread)
  2. YOLO / MediaPipe objects are passed in instead of module globals (the original module
     loads models and creates C:\\final_project\\pose_features at import -> never imported)
  3. the verbose print in calculate_yolo_angles is kept but routed through the same code path
Plus recreate_tags_resized(): resize_fhoto.py reproduced in memory (no file written).
"""
import io
import cv2
import numpy as np
from PIL import Image, ExifTags

MIN_SHOULDER_LENGTH = 0.10


def recreate_tags_resized(path, resample=None):
    """scripts/legacy/resize_fhoto.py in memory -> JPEG bytes."""
    img = Image.open(path).convert("RGB")
    img = img.resize((224, 224)) if resample is None else img.resize((224, 224), resample=resample)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", optimize=True, quality=85)
    return buf.getvalue()


def decode(jpeg_bytes):
    return cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)


# ======================= verbatim from extract_pose_features.py =======================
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


def crop_largest_person(image, yolo_det):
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


def extract_yolo_keypoints(cropped, yolo_pose):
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


def process_squat_image(image, yolo_det, yolo_pose, POSE):
    """process_squat_image() of extract_pose_features.py; `image` = cv2.imread result."""
    if image is None:
        return None, "unreadable"

    image = fix_rotation(image)

    cropped, bbox = crop_largest_person(image, yolo_det)
    if cropped is None:
        return None, "no_person"

    yolo_kpts_dict, yolo_kpts_norm = extract_yolo_keypoints(cropped, yolo_pose)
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


def process_bench_image(image, POSE):
    """process_bench_image() of extract_pose_features.py; `image` = cv2.imread result."""
    if image is None:
        return None, "unreadable"

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result    = POSE.process(image_rgb)
    if not result.pose_landmarks:
        return None, "no_pose"

    lm = result.pose_landmarks.landmark
    return extract_bench_features(lm), "ok"
# ======================= end verbatim =======================
