import cv2 
import mediapipe as mp
import os
import json
import numpy as np
import pandas as pd

# ---- הגדרות ----
IMAGE_FOLDER = r"C:\CNN_Azure\Labeled_dataset\All_data\new2\wrong"
LABELS_CSV = r"C:\CNN_Azure\Labeled_dataset\All_data\new2\squat_'wrong'_labeled.csv"
OUTPUT_FOLDER = r"C:\CNN_Azure\Labeled_dataset"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

CSV_OUTPUT = os.path.join(OUTPUT_FOLDER, "pose_features.csv")
JSON_FOLDER = os.path.join(OUTPUT_FOLDER, "json_keypoints")
IMG_FOLDER = os.path.join(OUTPUT_FOLDER, "annotated")
os.makedirs(JSON_FOLDER, exist_ok=True)
os.makedirs(IMG_FOLDER, exist_ok=True)

START_IMG = "ws_6_frame_0083.jpg"
MAX_IMAGES = 50

labels_df = pd.read_csv(LABELS_CSV)
labels_dict = labels_df.set_index("filename").to_dict("index")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
POSE_CONNECTIONS = mp_pose.POSE_CONNECTIONS
POSE_LANDMARKS = mp_pose.PoseLandmark
POSE = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=False, min_detection_confidence=0.5)

def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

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
    camera_angle = labels_dict.get(filename, {}).get("camera_angle", "unknown")

    try:
        img_h, img_w = image.shape[:2]
        annotated = image.copy()
        mp_drawing.draw_landmarks(annotated, result.pose_landmarks, POSE_CONNECTIONS)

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

        # זווית בין הגב לירך (כתף-ירך-ברך)
        shoulder_L = landmarks[POSE_LANDMARKS.LEFT_SHOULDER]
        hip_L = landmarks[POSE_LANDMARKS.LEFT_HIP]
        torso_angle_L = calculate_angle(shoulder_L, hip_L, knee_L)

        shoulder_R = landmarks[POSE_LANDMARKS.RIGHT_SHOULDER]
        hip_R = landmarks[POSE_LANDMARKS.RIGHT_HIP]
        torso_angle_R = calculate_angle(shoulder_R, hip_R, knee_R)

        json_data = {
            "angle_left_heel": angle_heel_L,
            "angle_left_foot": angle_foot_L,
            "angle_right_heel": angle_heel_R,
            "angle_right_foot": angle_foot_R,
            "torso_angle_left": torso_angle_L,
            "torso_angle_right": torso_angle_R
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
            "torso_angle_left": torso_angle_L,
            "torso_angle_right": torso_angle_R
        })

        print(f"[✔] Processed {filename} ({camera_angle})")

    except Exception as e:
        print(f"[⚠] Error in {filename}: {e}")

pd.DataFrame(results).to_csv(CSV_OUTPUT, index=False)
print(f"[✔] Completed. Results saved to: {CSV_OUTPUT}")
