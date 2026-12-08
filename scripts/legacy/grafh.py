import re
import matplotlib.pyplot as plt

# קריאת הקובץ
with open("C:/CNN_Azure/all_result.txt", "r", encoding="utf-8") as f:
    lines = f.readlines()

runs = []
current_run = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": [],
}

for line in lines:
    if "Epoch 1/" in line:
        # התחלה של ריצה חדשה
        if current_run["train_loss"]:
            runs.append(current_run)
            current_run = {
                "train_loss": [],
                "val_loss": [],
                "train_acc": [],
                "val_acc": [],
            }
    
    # חיפוש ערכי Loss ו-Accuracy
    train_match = re.search(r"Train Loss: ([\d.]+), Train Acc: ([\d.]+)%", line)
    val_match = re.search(r"Val Loss: ([\d.]+), Val Acc: ([\d.]+)%", line)
    
    if train_match:
        current_run["train_loss"].append(float(train_match.group(1)))
        current_run["train_acc"].append(float(train_match.group(2)))
    
    if val_match:
        current_run["val_loss"].append(float(val_match.group(1)))
        current_run["val_acc"].append(float(val_match.group(2)))

# הוספת הריצה האחרונה
if current_run["train_loss"]:
    runs.append(current_run)

print(f"🔍 נמצאו {len(runs)} ריצות.")

# ציור גרף Loss
plt.figure(figsize=(10, 6))
for i, run in enumerate(runs, 1):
    epochs = list(range(1, len(run["train_loss"]) + 1))
    plt.plot(epochs, run["train_loss"], label=f"Train Loss - Run {i}")
    plt.plot(epochs, run["val_loss"], label=f"Val Loss - Run {i}")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training & Validation Loss (All Runs)")
plt.legend()
plt.grid(True)
plt.savefig("Training_Loss_AllRuns.png")
plt.show()

# ציור גרף Accuracy
plt.figure(figsize=(10, 6))
for i, run in enumerate(runs, 1):
    epochs = list(range(1, len(run["train_acc"]) + 1))
    plt.plot(epochs, run["train_acc"], label=f"Train Acc - Run {i}")
    plt.plot(epochs, run["val_acc"], label=f"Val Acc - Run {i}")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Training & Validation Accuracy (All Runs)")
plt.legend()
plt.grid(True)
plt.savefig("Training_Accuracy_AllRuns.png")
plt.show()
