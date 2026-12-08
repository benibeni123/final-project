import os
import pandas as pd

# נתיב ראשי
base_dir = r"C:\Users\Ben\OneDrive - Holon Institute of Technology\שולחן העבודה\CNN_Azure\Labeled_dataset"

# מיפוי קבצי CSV לתיקיות ותתי-תיקיות
dataset_info = {
    "bench_correct": {"csv": "bench_correct.csv", "folder": "correct"},
    "bench_wrong":   {"csv": "bench_wrong.csv",   "folder": "wrong"},
    "squat_correct": {"csv": "squat_correct.csv", "folder": "correct"},
    "squat_wrong":   {"csv": "squat_wrong.csv",   "folder": "wrong"}
}

# עיבוד כל סט
for dataset, info in dataset_info.items():
    csv_path = os.path.join(base_dir, info["csv"])
    image_folder = os.path.join(base_dir, dataset, info["folder"])
    true_label = info["folder"]

    if not os.path.exists(csv_path) or not os.path.exists(image_folder):
        print(f"❌ דילוג על {dataset} – נתיב חסר.")
        continue

    print(f"\n🔧 מעדכן תיוגים ב־{csv_path} לפי מיקום פיזי בתיקיה...")

    df = pd.read_csv(csv_path)
    existing_files = set(os.listdir(image_folder))

    # שמירה רק של שורות שהקובץ קיים וגם תיקון label אם צריך
    def fix_label(row):
        if row['filename'] in existing_files:
            row['label'] = true_label
            return row
        return None

    new_df = df.apply(fix_label, axis=1).dropna()
    new_df.to_csv(csv_path, index=False)

    print(f"✅ נשמר בהצלחה: {csv_path} | {len(new_df)} שורות נשמרו.")

print("\n🎯 הסתיים עדכון התיוגים לפי מיקום התמונות.")
