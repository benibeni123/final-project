import cv2
import mediapipe as mp
import os
import json
import numpy as np
import pandas as pd

# ---- הגדרות ----
IMAGE_FOLDER = r"C:\CNN_Azure\Labeled_dataset\tag_image_final\bench_wrong"
OUTPUT_FOLDER = r"C:\CNN_Azure\Labeled_dataset\angles_bench_'wrong'"

# יצירת תיקיות הפלט
CSV_FOLDER = os.path.join(OUTPUT_FOLDER, "csv_angles")
JSON_FOLDER = os.path.join(OUTPUT_FOLDER, "json_angles")
IMAGE_OUTPUT_FOLDER = os.path.join(OUTPUT_FOLDER, "images")

os.makedirs(CSV_FOLDER, exist_ok=True)
os.makedirs(JSON_FOLDER, exist_ok=True)
os.makedirs(IMAGE_OUTPUT_FOLDER, exist_ok=True)

CSV_OUTPUT = os.path.join(CSV_FOLDER, "bench_angles_named.csv")

START_IMG = "b_24_frame_0045.jpg"
MAX_IMAGES = 100

# ---- MediaPipe Pose ----
mp_pose = mp.solutions.pose
POSE = mp_pose.Pose(static_image_mode=True, model_complexity=2, enable_segmentation=False, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ---- פונקציה לחישוב זוויות ----
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y, a.z])
    b = np.array([b.x, b.y, b.z])
    c = np.array([c.x, c.y, c.z])
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine, -1.0, 1.0))
    return np.degrees(angle)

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
        # ---- חישוב זוויות רלוונטיות ל־Bench Press ----
        angles = {
            "angle_23_hip_right": calculate_angle(lm[11], lm[23], lm[25]),
            "angle_24_hip_left": calculate_angle(lm[12], lm[24], lm[26]),
            "angle_25_knee_right": calculate_angle(lm[23], lm[25], lm[27]),
            "angle_26_knee_left": calculate_angle(lm[24], lm[26], lm[28]),
            "angle_27_ankle_right": calculate_angle(lm[25], lm[27], lm[31]),
            "angle_28_ankle_left": calculate_angle(lm[26], lm[28], lm[32]),
            "angle_15_wrist_right": calculate_angle(lm[13], lm[15], lm[21]),
            "angle_16_wrist_left": calculate_angle(lm[14], lm[16], lm[22])
        }

        # ---- שמירת JSON עם שדות נוספים ----
        json_data = {
            "image": filename,
            "exercise": "bench",
            "data": angles
        }
        json_filename = os.path.join(JSON_FOLDER, filename.replace(".jpg", ".json").replace(".png", ".json"))
        with open(json_filename, 'w') as jf:
            json.dump(json_data, jf, indent=2)

        # ---- הוספה ל־CSV ----
        row = {
            "image": filename,
            "exercise": "bench"
        }
        row.update(angles)
        results.append(row)

        # ---- שמירת תמונה עם שלד (רק 100 ראשונות) ----
        if saved_images < MAX_IMAGES:
            annotated_image = image.copy()
            mp_drawing.draw_landmarks(annotated_image, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            output_img_path = os.path.join(IMAGE_OUTPUT_FOLDER, filename)
            cv2.imwrite(output_img_path, annotated_image)
            saved_images += 1

        print(f"[✔] Processed {filename}")

    except Exception as e:
        print(f"[⚠] Error in {filename}: {e}")

# ---- יצוא לקובץ CSV ----
pd.DataFrame(results).to_csv(CSV_OUTPUT, index=False)
print(f"[✔] All done. Results saved to: {CSV_OUTPUT}")
