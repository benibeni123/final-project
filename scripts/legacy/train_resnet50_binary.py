# train_resnet50_binary.py
# Script with resume support, directory-structured dataset, and tqdm progress bars

import os
import logging
import multiprocessing

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ============================
# Paths & Configurations
# ============================
csv_path    = r"C:\CNN_Azure\Labeled_dataset\tags_resized\labeled_data.csv"
root_dir    = r"C:\CNN_Azure\Labeled_dataset\tags_resized"
output_dir  = r"C:\CNN_Azure\Labeled_dataset\resnet50_run"
checkpoint_path = os.path.join(output_dir, "checkpoint.pth")
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# Setup Logging
# ============================
def setup_logging():
    logging.basicConfig(
        filename=os.path.join(output_dir, "train.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.info(f"Using device: {device}")

# ============================
# Dataset
# ============================
class PoseDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform):
        df = pd.read_csv(csv_file)
        logging.info(f"Loaded CSV with {len(df)} entries")
        self.transform = transform
        self.samples = []
        for _, row in df.iterrows():
            exercise = row['exercise']
            label_val = int(row['label'])
            suffix = 'correct' if label_val == 1 else 'wrong'
            subdir = f"{exercise}_{suffix}"
            img_path = os.path.join(root_dir, subdir, row['filename'])
            if os.path.isfile(img_path):
                self.samples.append((img_path, label_val))
        logging.info(f"Collected {len(self.samples)}/{len(df)} valid samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224), (0, 0, 0))
        img = self.transform(img)
        return img, label

# ============================
# Save / Load Checkpoint
# ============================
def save_checkpoint(state):
    torch.save(state, checkpoint_path)


def load_checkpoint(model, optimizer):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    history = ckpt['history']
    start_epoch = ckpt['epoch'] + 1
    logging.info(f"Resuming from epoch {start_epoch}")
    return start_epoch, history

# ============================
# Main Training + Eval
# ============================
def main():
    setup_logging()

    # Transforms
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Dataset and split
    ds = PoseDataset(csv_path, root_dir, train_tf)
    if len(ds) == 0:
        raise RuntimeError("No valid samples found; check CSV and folders.")
    n_train = int(0.8 * len(ds))
    n_val = len(ds) - n_train
    train_ds, val_ds = random_split(ds, [n_train, n_val])
    val_ds.dataset.transform = val_tf

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    logging.info(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")
    print(f"[INFO] Train: {len(train_ds)}, Val: {len(val_ds)}, Device: {device}")

    # Model, loss, optimizer
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # History & resume
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    start_epoch = 0
    if os.path.exists(checkpoint_path):
        start_epoch, history = load_checkpoint(model, optimizer)

    # Training loop
    epochs = 3
    ys, ps = [], []
    for ep in range(start_epoch, epochs):
        print(f"\n=== Epoch {ep+1}/{epochs} ===")

        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {ep+1} [train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        avg_train_loss = train_loss / train_total
        train_acc = train_correct / train_total

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        ys.clear()
        ps.clear()
        for images, labels in tqdm(val_loader, desc=f"Epoch {ep+1} [val]"):
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                outputs = model(images)
                loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
            ys.extend(labels.cpu().tolist())
            ps.extend(preds.cpu().tolist())
        avg_val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        # Log metrics
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        prec = precision_score(ys, ps, average='weighted', zero_division=0)
        rec = recall_score(ys, ps, average='weighted', zero_division=0)
        f1 = f1_score(ys, ps, average='weighted', zero_division=0)

        msg = (
            f"Train L={avg_train_loss:.4f},Acc={train_acc:.4f} | "
            f"Val L={avg_val_loss:.4f},Acc={val_acc:.4f},"
            f"P={prec:.4f},R={rec:.4f},F1={f1:.4f}"
        )
        print(msg)
        logging.info(msg)

        # Save checkpoint
        save_checkpoint({
            'epoch': ep,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'history': history
        })

    # Confusion Matrix
    cm = confusion_matrix(ys, ps)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()

    # Plot Loss and Accuracy Curves
    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'],   label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Loss Over Epochs')
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'))
    plt.close()

    plt.figure()
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'],   label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Accuracy Over Epochs')
    plt.savefig(os.path.join(output_dir, 'accuracy_curve.png'))
    plt.close()

    print(f"Training complete, outputs in {output_dir}")
         

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
