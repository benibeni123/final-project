import os
import pandas as pd
from PIL import Image, ImageTk, ImageOps
import tkinter as tk
from tkinter import filedialog, messagebox

# ============================
# Choose folder
# ============================
folder_selected = filedialog.askdirectory(title="בחר תיקייה לתחילת תיוג")
if not folder_selected:
    raise Exception("לא נבחרה תיקייה!")

# Extract exercise name from folder (e.g., bench or squat)
folder_name = os.path.basename(folder_selected)
if not any(name in folder_name for name in ['bench', 'squat']):
    raise ValueError("שם התיקייה חייב להכיל bench או squat")

exercise = 'bench' if 'bench' in folder_name else 'squat'

# Create root output folder
main_folder = os.path.dirname(folder_selected)
tag_root = os.path.join(main_folder, "photo_tag")
os.makedirs(tag_root, exist_ok=True)

# Define subfolders
correct_folder = os.path.join(tag_root, f"{exercise}_correct")
wrong_folder = os.path.join(tag_root, f"{exercise}_wrong")

os.makedirs(correct_folder, exist_ok=True)
os.makedirs(wrong_folder, exist_ok=True)

# Path for CSV
csv_path = os.path.join(tag_root, "labeled_data.csv")

# Read or initialize CSV
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    labeled_files = set(df['filename'])
else:
    df = pd.DataFrame(columns=["exercise", "camera_angle", "label", "filename"])
    labeled_files = set()

# Image list
valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
all_images = sorted([img for img in os.listdir(folder_selected) if img.lower().endswith(valid_extensions)])
remaining_images = [img for img in all_images if img not in labeled_files]
total_images = len(remaining_images)

# Camera angles
angle_mapping = {
    'Side': 'side',
    'Front': 'front',
    'Oblique': 'oblique',
    'Top': 'top',
    'Back': 'back'
}

# ============================
# Save function
# ============================
def save_label(camera_angle, label):
    global img_name, index, df

    df = pd.concat([df, pd.DataFrame([{
        "exercise": exercise,
        "camera_angle": camera_angle,
        "label": label,
        "filename": img_name
    }])], ignore_index=True)
    df.to_csv(csv_path, index=False)

    img_path = os.path.join(folder_selected, img_name)
    dest_folder = correct_folder if label == 1 else wrong_folder
    os.makedirs(dest_folder, exist_ok=True)
    dest_path = os.path.join(dest_folder, img_name)
    img = Image.open(img_path)
    img.save(dest_path)

# ============================
# GUI Functions
# ============================
def next_image():
    global index, img_name

    if index >= total_images:
        messagebox.showinfo("סיום", "✅ כל התמונות תויגו!")
        root.quit()
        return

    img_name = remaining_images[index]
    img_path = os.path.join(folder_selected, img_name)

    pil_img = Image.open(img_path)
    pil_img = ImageOps.exif_transpose(pil_img)
    pil_img.thumbnail((600, 600), Image.Resampling.LANCZOS)

    tk_img = ImageTk.PhotoImage(pil_img)
    image_label.configure(image=tk_img)
    image_label.image = tk_img

    index_label.config(text=f"תמונה {index+1} מתוך {total_images}")
    index += 1

def skip():
    next_image()

def tag_and_advance(angle, label):
    save_label(angle, label)
    next_image()

# ============================
# GUI Setup
# ============================
root = tk.Tk()
root.title(f"תיוג תמונות - {exercise.upper()}")

index = 0
img_name = None

image_label = tk.Label(root)
image_label.pack()

index_label = tk.Label(root, text="")
index_label.pack()

button_frame_correct = tk.Frame(root)
button_frame_correct.pack(pady=5)
tk.Label(button_frame_correct, text="תיוג נכון (Correct)").pack()
for angle_key in angle_mapping:
    btn = tk.Button(button_frame_correct, text=f"Correct {angle_key} = 1", width=15, bg="lightgreen",
                    command=lambda a=angle_mapping[angle_key]: tag_and_advance(a, 1))
    btn.pack(side=tk.LEFT, padx=2)

button_frame_wrong = tk.Frame(root)
button_frame_wrong.pack(pady=5)
tk.Label(button_frame_wrong, text="תיוג שגוי (Wrong)").pack()
for angle_key in angle_mapping:
    btn = tk.Button(button_frame_wrong, text=f"Wrong {angle_key} = 0", width=15, bg="salmon",
                    command=lambda a=angle_mapping[angle_key]: tag_and_advance(a, 0))
    btn.pack(side=tk.LEFT, padx=2)

tk.Button(root, text="⏩ דילוג", width=10, bg="yellow", command=skip).pack(pady=10)

next_image()
root.mainloop()
