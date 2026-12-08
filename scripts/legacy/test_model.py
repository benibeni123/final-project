import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import json

# הגדרת ארכיטקטורת המודל (כמו בקוד שלך)
class CustomCNN(torch.nn.Module):
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
        # העתק את ה־features וה־classifier שלך מכאן
        # …
        # לדוגמה:
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            # הוסף את כל השכבות…
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d((7,7)),
            torch.nn.Flatten(),
            torch.nn.Linear(256*7*7, 512),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(512, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

def load_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device).eval()
    return model

if __name__ == "__main__":
    # מיקום ה־checkpoint ושמות המחלקות
    checkpoint_path = "best_model_run_1.pth"
    # הגדר כאן לפי הצורך
    class_idx_to_label = {0: "bad", 1: "good"}  # עדכן לפי המיפוי שלך

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # יוצרים את המודל ומטעינים checkpoint
    model = CustomCNN(num_classes=len(class_idx_to_label))
    model = load_checkpoint(model, checkpoint_path, device)

    # הגדרת טרנספורמים של ולידציה
    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    # כאן תגדיר את קבוצת התמונות לבדיקה: [(path, true_label_index), ...]
    test_images = [
        (r"C:\CNN_Azure\test\img001.jpg", 1),
        (r"C:\CNN_Azure\test\img042.jpg", 0),
        (r"C:\CNN_Azure\test\img123.jpg", 1),
    ]

    results = []
    for img_path, true_label in test_images:
        img = Image.open(img_path).convert("RGB")
        x = val_transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits, dim=1)[0]
            pred_idx = probs.argmax().item()
            pred_prob = probs[pred_idx].item()

        results.append({
            "image": os.path.basename(img_path),
            "true": class_idx_to_label[true_label],
            "pred": class_idx_to_label[pred_idx],
            "confidence": f"{pred_prob*100:.1f}%"
        })

    # הדפסת התוצאות
    print("\nTest Results:")
    print("-"*40)
    for r in results:
        print(f"{r['image']:<12} | true: {r['true']:<5} → pred: {r['pred']:<5} ({r['confidence']})")
