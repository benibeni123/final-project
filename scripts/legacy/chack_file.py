import matplotlib.pyplot as plt
import cv2
import os
import numpy as np
import shutil


# עדכן לנתיב שלך
data_dir = r'C:/CNN_Azure/Labeled_dataset/tag_image_final'

# רק תיקיות
classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

# משתנים לאיסוף הגדלים
heights = []
widths = []

for cls in classes:
    folder_path = os.path.join(data_dir, cls)
    for image in os.listdir(folder_path):
        path = os.path.join(folder_path, image)
        img = cv2.imread(path)
        if img is not None:
            h, w, _ = img.shape
            heights.append(h)
            widths.append(w)


# יצירת תיקיית יעד לחריגים (אם לא קיימת)
output_dir = os.path.join(data_dir, 'outliers')
os.makedirs(output_dir, exist_ok=True)

# חישוב גבולות חריגות
height_upper = np.mean(heights) + 2 * np.std(heights)
width_upper = np.mean(widths) + 2 * np.std(widths)

print(f"סף חריגות – גובה > {height_upper:.0f}, רוחב > {width_upper:.0f}\n")
print(f"גבול חריגות לגובה: {height_upper:.2f}")
print(f"גבול חריגות לרוחב: {width_upper:.2f}")

outliers = []

for cls in classes:
    folder_path = os.path.join(data_dir, cls)
    for image in os.listdir(folder_path):
        path = os.path.join(folder_path, image)
        img = cv2.imread(path)
        if img is not None:
            h, w, _ = img.shape
            if h > height_upper or w > width_upper:
                outliers.append((cls, image, h, w))

 # יצירת תיקייה לקטגוריה בתוך outliers
                target_folder = os.path.join(output_dir, cls)
                os.makedirs(target_folder, exist_ok=True)

                # העתקה
                shutil.copy(path, os.path.join(target_folder, image))
               
print(f"📦 הועתקו {len(outliers)} תמונות חריגות לתיקייה: outliers/")
print(f"נמצאו {len(outliers)} תמונות חריגות בגודל:\n")
for o in outliers:
    print(f"📸 {o[0]}/{o[1]} – {o[2]}x{o[3]} פיקסלים")

# יצירת תיקיית יעד לחריגים (אם לא קיימת)
output_dir = os.path.join(data_dir, 'outliers')
os.makedirs(output_dir, exist_ok=True)


# הצגת ההיסטוגרמות
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.hist(heights, bins=30, color='skyblue', edgecolor='black')
plt.title('התפלגות גבהים (Height)')
plt.xlabel('Pixels')
plt.ylabel('מספר תמונות')

plt.subplot(1, 2, 2)
plt.hist(widths, bins=30, color='salmon', edgecolor='black')
plt.title('התפלגות רוחבים (Width)')
plt.xlabel('Pixels')
plt.ylabel('מספר תמונות')

plt.suptitle('📊 היסטוגרמה – גובה ורוחב תמונות')
plt.tight_layout()
plt.show()

##סטטיסטיקטת
print("סטטיסטיקות על הגבהים:")
print(f"ממוצע: {np.mean(heights):.2f}")
print(f"חציון: {np.median(heights):.2f}")
print(f"סטיית תקן: {np.std(heights):.2f}")
print(f"מינימום: {np.min(heights)}, מקסימום: {np.max(heights)}\n")

print("סטטיסטיקות על הרוחבים:")
print(f"ממוצע: {np.mean(widths):.2f}")
print(f"חציון: {np.median(widths):.2f}")
print(f"סטיית תקן: {np.std(widths):.2f}")
print(f"מינימום: {np.min(widths)}, מקסימום: {np.max(widths)}")
