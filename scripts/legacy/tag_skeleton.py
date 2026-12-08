import cv2
import mediapipe as mp
import os
import json
import numpy as np
import pandas as pd

# ---- הגדרות ----
IMAGE_FOLDER = r"C:\CNN_Azure\Labeled_dataset\All_data\new\wrong"
OUTPUT_FOLDER = r"C:\CNN_Azure\Labeled_dataset"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CSV_OUTPUT = os.path.join(OUTPUT_FOLDER, "pose_features.csv")
JSON_FOLDER = os.path.join(OUTPUT_FOLDER, "json_keypoints")
IMG_FOLDER = os.path.join(OUTPUT_FOLDER, "annotated")
os.makedirs(JSON_FOLDER, exist_ok=True)
os.makedirs(IMG_FOLDER, exist_ok=True)

START_IMG = "ws_6_frame_0083.jpg"
MAX_IMAGES = 50

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS
POSE_LANDMARKS = mp_pose.PoseLandmark
POSE = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=False, min_detection_confidence=0.5)

# ---- פונקציות עזר ----
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def external_heel_angle(knee, heel, foot):
    v1 = np.array([knee.x - heel.x, knee.y - heel.y])
    v2 = np.array([foot.x - heel.x, foot.y - heel.y])
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    angle_rad = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return 180 - np.degrees(angle_rad)

# ---- הרצת הניתוח ----
all_images = sorted([f for f in os.listdir(IMAGE_FOLDER) if f.endswith(('.jpg', '.png'))])
start_index = all_images.index(START_IMG)
images_to_process = all_images[start_index:start_index + MAX_IMAGES]

results = []

for filename in images_to_process:
    img_path = os.path.join(IMAGE_FOLDER, filename)
    image = cv2.imread(img_path)
    if image is None:
        print(f"[!] Failed to load {filename}")
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = POSE.process(image_rgb)

    if not result.pose_landmarks:
        print(f"[!] No pose detected in {filename}")
        continue

    landmarks = result.pose_landmarks.landmark

    try:
        knee_L = landmarks[POSE_LANDMARKS.LEFT_KNEE]
        heel_L = landmarks[POSE_LANDMARKS.LEFT_HEEL]
        foot_L = landmarks[POSE_LANDMARKS.LEFT_FOOT_INDEX]

        knee_R = landmarks[POSE_LANDMARKS.RIGHT_KNEE]
        heel_R = landmarks[POSE_LANDMARKS.RIGHT_HEEL]
        foot_R = landmarks[POSE_LANDMARKS.RIGHT_FOOT_INDEX]

        angle_heel_L = calculate_angle(foot_L, heel_L, knee_L)
        angle_foot_L = calculate_angle(heel_L, foot_L, knee_L)
        angle_heel_R = calculate_angle(foot_R, heel_R, knee_R)
        angle_foot_R = calculate_angle(heel_R, foot_R, knee_R)

        ext_angle_L = external_heel_angle(knee_L, heel_L, foot_L)
        ext_angle_R = external_heel_angle(knee_R, heel_R, foot_R)

        heel_lifted_L = (heel_L.y - foot_L.y) < -0.03
        heel_lifted_R = (heel_R.y - foot_R.y) < -0.03

        img_h, img_w = image.shape[:2]
        knee_distance_px = np.linalg.norm(np.array([knee_L.x - knee_R.x, knee_L.y - knee_R.y])) * img_w

        annotated = image.copy()
        mp_drawing.draw_landmarks(annotated, result.pose_landmarks, POSE_CONNECTIONS)

        def draw_leg_triangle(knee, heel, foot, color=(0, 255, 0), label=""):
            pt_k = tuple(np.multiply([knee.x, knee.y], [img_w, img_h]).astype(int))
            pt_h = tuple(np.multiply([heel.x, heel.y], [img_w, img_h]).astype(int))
            pt_f = tuple(np.multiply([foot.x, foot.y], [img_w, img_h]).astype(int))
            cv2.line(annotated, pt_k, pt_h, color, 2)
            cv2.line(annotated, pt_h, pt_f, color, 2)
            cv2.line(annotated, pt_f, pt_k, color, 2)
            cv2.circle(annotated, pt_h, 6, (255, 0, 0), -1)
            cv2.circle(annotated, pt_f, 6, (0, 0, 255), -1)
            cv2.putText(annotated, f"{label}_heel", pt_h, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(annotated, f"{label}_foot", pt_f, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(annotated, f"{label}_knee", pt_k, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        draw_leg_triangle(knee_L, heel_L, foot_L, label="L")
        draw_leg_triangle(knee_R, heel_R, foot_R, label="R")

        if heel_lifted_L:
            cv2.putText(annotated, "L HEEL UP", (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        if heel_lifted_R:
            cv2.putText(annotated, "R HEEL UP", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        json_data = {
            "left_knee": {"x": knee_L.x, "y": knee_L.y},
            "right_knee": {"x": knee_R.x, "y": knee_R.y},
            "left_heel": {"x": heel_L.x, "y": heel_L.y},
            "right_heel": {"x": heel_R.x, "y": heel_R.y},
            "left_foot_index": {"x": foot_L.x, "y": foot_L.y},
            "right_foot_index": {"x": foot_R.x, "y": foot_R.y},
            "angle_left_heel": angle_heel_L,
            "angle_left_foot": angle_foot_L,
            "angle_right_heel": angle_heel_R,
            "angle_right_foot": angle_foot_R,
            "external_angle_left": ext_angle_L,
            "external_angle_right": ext_angle_R,
            "heel_lifted_left": heel_lifted_L,
            "heel_lifted_right": heel_lifted_R,
            "knee_distance_px": knee_distance_px
        }
        with open(os.path.join(JSON_FOLDER, filename.replace(".jpg", ".json")), 'w') as jf:
            json.dump(json_data, jf, indent=2)

        cv2.imwrite(os.path.join(IMG_FOLDER, filename), annotated)

        results.append({
            "image": filename,
            "angle_left_heel": angle_heel_L,
            "angle_left_foot": angle_foot_L,
            "angle_right_heel": angle_heel_R,
            "angle_right_foot": angle_foot_R,
            "external_angle_left": ext_angle_L,
            "external_angle_right": ext_angle_R,
            "heel_lifted_left": heel_lifted_L,
            "heel_lifted_right": heel_lifted_R,
            "knee_distance_px": knee_distance_px
        })

        print(f"[✔] Processed {filename}")

    except Exception as e:
        print(f"[⚠] Error in {filename}: {e}")

# ---- שמירת CSV ----
pd.DataFrame(results).to_csv(CSV_OUTPUT, index=False)
print(f"[✔] Completed. Results saved to: {CSV_OUTPUT}")