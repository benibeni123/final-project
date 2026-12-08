import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1) נתיב לתיקיית הפרויקט ולקובץ ה-CSV
project_root = r"C:\CNN_Azure\Labeled_dataset"
csv_path     = os.path.join(project_root, "combined_dataset.csv")

# 2) קריאת הקובץ וניקוי תווים עודפים
df = pd.read_csv(csv_path)
df["filename"] = df["filename"].astype(str).str.strip().str.lower()
df["label"]    = df["label"].astype(str).str.strip().str.lower()

# 3) זיהוי סוג התרגיל לפי התחילית (כולל wb/ws)
def get_exercise(fn: str) -> str:
    key = fn.lower().split("_", 1)[0]
    if key.startswith("b") or key.startswith("wb"):
        return "bench"
    elif key.startswith("s") or key.startswith("ws"):
        return "squat"
    else:
        return ""

# 4) חיפוש מלא כולל תתי-תיקיות
def find_full_path(row) -> str:
    ex_folder = f"{get_exercise(row['filename'])}_{row['label']}"
    base_dir = os.path.join(project_root, ex_folder)
    for root, dirs, files in os.walk(base_dir):
        if row["filename"] in files:
            return os.path.join(root, row["filename"])
    return None

df["full_path"] = df.apply(find_full_path, axis=1)
df["exists"]    = df["full_path"].apply(lambda p: bool(p) and os.path.exists(p))

# 5) דיאגנוסטיקה בסיסית
total = len(df)
found = df["exists"].sum()
print(f"Total rows in CSV: {total} | Files found: {found}")
if found == 0:
    raise RuntimeError("\u26a0\ufe0f לא נמצא אף קובץ – ודא שמבנה התיקיות תקין!")

print("Labels after filter:", df[df["exists"]]["label"].unique())
print("Samples per label (after filtering):")
print(df[df["exists"]]["label"].value_counts())

# 6) סינון לקבצים קיימים בלבד
df = df[df["exists"]].reset_index(drop=True)

# 7) הגדרת מחלקות
classes    = sorted(df["label"].unique())
class_mode = "binary" if len(classes) == 2 else "categorical"
print(f"Using classes: {classes} | class_mode: {class_mode}")

# 8) פיצול ל-Train/Val
train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)

# 9) יצירת גנרטורים
datagen = ImageDataGenerator(rescale=1.0/255)
train_gen = datagen.flow_from_dataframe(
    train_df,
    x_col="full_path", y_col="label",
    target_size=(128,128),
    class_mode=class_mode,
    batch_size=32,
    shuffle=True
)
val_gen = datagen.flow_from_dataframe(
    val_df,
    x_col="full_path", y_col="label",
    target_size=(128,128),
    class_mode=class_mode,
    batch_size=32,
    shuffle=False
)

# 10) בניית רשת ה-CNN
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# 11) אימון ושמירה
history = model.fit(
    train_gen,
    epochs=10,
    validation_data=val_gen
)
model.save("first_model.h5")
print("\nModel saved to first_model.h5")

# 12) גרפים של Accuracy ו-Loss
epochs = range(1, len(history.history["accuracy"]) + 1)

plt.figure()
plt.plot(epochs, history.history["accuracy"],  'bo-', label="Train acc")
plt.plot(epochs, history.history["val_accuracy"], 'r*-', label="Val acc")
plt.title("Training and Validation Accuracy")
plt.legend()

plt.figure()
plt.plot(epochs, history.history["loss"],  'bo-', label="Train loss")
plt.plot(epochs, history.history["val_loss"], 'r*-', label="Val loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.show()