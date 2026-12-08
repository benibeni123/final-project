import pandas as pd
import os

# נתיב לתיקיה
base_dir = r"C:\Users\Ben\OneDrive - Holon Institute of Technology\שולחן העבודה\CNN_Azure\Labeled_dataset"

# רשימת הקבצים + תג exercise
files_info = [
    ("bench_correct.csv", "bench"),
    ("bench_wrong.csv", "bench"),
    ("squat_correct.csv", "squat"),
    ("squat_wrong.csv", "squat"),
]

all_dfs = []

for file_name, exercise in files_info:
    path = os.path.join(base_dir, file_name)
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["exercise"] = exercise
        all_dfs.append(df)

# איחוד ושמירה
combined_df = pd.concat(all_dfs, ignore_index=True)
combined_df.to_csv(os.path.join(base_dir, "combined_dataset.csv"), index=False)

print("✅ הקובץ combined_dataset.csv נוצר בהצלחה.")
