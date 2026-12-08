import cv2
import mediapipe as mp
import os
import json
import numpy as np
import pandas as pd

# ---- הגדרות ----
IMAGE_FOLDER = r"C:\CNN_Azure\Labeled_dataset\tag_image_final\squat_wrong"
OUTPUT_FOLDER = r"C:\CNN_Azure\Labeled_dataset\angles_squat_wrong"

# יצירת תיקיות הפלט
CSV_FOLDER = os.path.join(OUTPUT_FOLDER, "csv_angles")
JSON_FOLDER = os.path.join(OUTPUT_FOLDER, "json_angles")
IMAGE_OUTPUT_FOLDER = os.path.join(OUTPUT_FOLDER, "images")

os.makedirs(CSV_FOLDER, exist_ok=True)
os.makedirs(JSON_FOLDER, exist_ok=True)
os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)

CSV_OUTPUT = os.path.join(CSV_FOLDER, "joint_angles_named.csv")

START_IMG = "s_22_frame_0065.jpg"
MAX_IMAGES = 100  # מספר התמונות שישמרו כולל הדמיה

# ---- MediaPipe Pose ----
mp_pose = mp.solutions.pose
POSE = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=False, min_detection_confidence=0.5)
POSE_LANDMARKS = mp_pose.PoseLandmark

# ---- חישוב זווית תלת־ממדית ----
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    return np.degrees(angle)

# ---- חישוב מרחק בין שתי נקודות תלת־ממדיות ----
def calculate_distance(p1, p2):
    a = np.array([p1.x, p1.y, p1.z])
    b = np.array([p2.x, p2.y, p2.z])
    return np.linalg.norm(a - b)

# ---- קריאת התמונות ----
all_images = sorted([f for f in os.listdir(IMAGE_FOLDER) if f.endswith(('.jpg', '.png'))])
start_index = all_images.index(START_IMG)
images_to_process = all_images[start_index:]

results = []
saved_images = 0

for filename in images_to_process:
    image_path = os.path.join(IMAGE_FOLDER, filename)
    image = cv2.imread(image_path)
    if image is None:
        print(f"[!] Failed to load {filename}")
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = POSE.process(image_rgb)

    if not result.pose_landmarks:
        print(f"[!] No pose detected in {filename}")
        continue

    lm = result.pose_landmarks.landmark

    try:
        # ---- חישוב זוויות ----
        angles = {
            "angle_23_hip_right": calculate_angle(lm[11], lm[23], lm[25]),
            "angle_24_hip_left": calculate_angle(lm[12], lm[24], lm[26]),
            "angle_25_knee_right": calculate_angle(lm[23], lm[25], lm[27]),
            "angle_26_knee_left": calculate_angle(lm[24], lm[26], lm[28]),
            "angle_27_ankle_right": calculate_angle(lm[25], lm[27], lm[31]),
            "angle_28_ankle_left": calculate_angle(lm[26], lm[28], lm[32])
        }

        # ---- חישוב אורכים ----
        length_shoulders = calculate_distance(lm[11], lm[12])
        length_knees = calculate_distance(lm[25], lm[26])

        # ---- איחוד כל התוצאות למילון אחד ----
        data = {
            **angles,
            "length_shoulders": length_shoulders,
            "length_knees": length_knees
        }

        # ---- שמירת JSON ----
        json_data = {
            "image": filename,
            "exercise": "squat",
            "data": data
        }
        json_filename = os.path.join(JSON_FOLDER, filename.replace(".jpg", ".json").replace(".png", ".json"))
        with open(json_filename, 'w') as jf:
            json.dump(json_data, jf, indent=2)

        # ---- הוספה ל־CSV ----
        row = {
            "image": filename,
            "exercise": "squat"
        }
        row.update(data)
        results.append(row)

        # ---- שמירת תמונה עם שלד (רק 100 ראשונות) ----
        if saved_images < MAX_IMAGES:
            annotated_image = image.copy()
            mp.solutions.drawing_utils.draw_landmarks(
                annotated_image, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            output_img_path = os.path.join(IMAGE_OUTPUT_FOLDER, filename)
            cv2.imwrite(output_img_path, annotated_image)
            saved_images += 1

        print(f"[✔] Processed {filename}")

    except Exception as e:
        print(f"[⚠] Error in {filename}: {e}")

# ---- יצוא לקובץ CSV ----
pd.DataFrame(results).to_csv(CSV_OUTPUT, index=False)
print(f"[✔] All done. Results saved to: {CSV_OUTPUT}")
