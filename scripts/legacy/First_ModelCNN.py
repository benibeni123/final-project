import os
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.utils import save_image
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import json
import glob 


# -------------------- Setup Logging --------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cnn_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# -------------------- Dataset Class --------------------
class ImageDataset(Dataset):
    def __init__(self, csv_path, root_dir, transform=None):
        self.data = pd.read_csv(csv_path)
        self.root_dir = root_dir
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Get unique labels and create label mapping

        self.labels = sorted(self.data['label'].unique())
        self.label_to_idx = {label: idx for idx, label in enumerate(self.labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}

        logger.info(f"Dataset loaded with {len(self.data)} samples and {len(self.labels)} classes")
        logger.info(f"Classes: {self.labels}")

    def __len__(self):
          return len(self.data)

    def __getitem__(self, idx):
       
          if torch.is_tensor(idx):
            idx = idx.tolist()

          img_name = self.data.iloc[idx]['filename']

    # חפש את התמונה בכל תיקיות המשנה
          search_path = os.path.join(self.root_dir, '**', img_name)
          matches = glob.glob(search_path, recursive=True)

          if matches:
            image_path = matches[0]
            try:
             image = Image.open(image_path).convert('RGB')
            except Exception as e:
             logger.error(f"Error loading image {image_path}: {e}")
             image = Image.new('RGB', (224, 224), (0, 0, 0))  # fallback black image
          else:
             logger.error(f"Image not found: {img_name}")
             image = Image.new('RGB', (224, 224), (0, 0, 0))  # fallback

          if self.transform:
             image = self.transform(image)

          label = self.data.iloc[idx]['label']
          label_idx = self.label_to_idx[label]

          return image, label_idx

# -------------------- CNN Model Definition --------------------
class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
        
        # Feature extraction layers
        self.features = nn.Sequential(
            # First block
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Second block
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
            
            # Third block
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------- Training and Validation Functions --------------------
def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc="Training")
    
    for batch_idx, (data, target) in enumerate(progress_bar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation")
        
        for batch_idx, (data, target) in enumerate(progress_bar):
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            progress_bar.set_postfix({
                'Loss': f'{running_loss/(batch_idx+1):.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc, all_predictions, all_targets

def calculate_metrics(predictions, targets):
    accuracy = accuracy_score(targets, predictions)
    precision = precision_score(targets, predictions, average='weighted', zero_division=0)
    recall = recall_score(targets, predictions, average='weighted', zero_division=0)
    f1 = f1_score(targets, predictions, average='weighted', zero_division=0)
    
    # Also calculate per-class metrics
    precision_per_class = precision_score(targets, predictions, average=None, zero_division=0)
    recall_per_class = recall_score(targets, predictions, average=None, zero_division=0)
    f1_per_class = f1_score(targets, predictions, average=None, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist()
    }

def plot_confusion_matrix(targets, predictions, class_names, save_path):
    cm = confusion_matrix(targets, predictions)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def print_detailed_metrics(metrics, class_names, epoch=None):
    """Print detailed metrics in a formatted way"""
    print("\n" + "="*60)
    if epoch is not None:
        print(f"DETAILED METRICS - EPOCH {epoch}")
    else:
        print("DETAILED METRICS")
    print("="*60)
    
    print(f"Overall Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"Overall Precision: {metrics['precision']:.4f}")
    print(f"Overall Recall:    {metrics['recall']:.4f}")
    print(f"Overall F1-Score:  {metrics['f1_score']:.4f}")
    
    print("\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 60)
    
    for i, class_name in enumerate(class_names):
        if i < len(metrics['precision_per_class']):
            precision = metrics['precision_per_class'][i]
            recall = metrics['recall_per_class'][i]
            f1 = metrics['f1_per_class'][i]
            print(f"{class_name:<15} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
    
    print("="*60)

def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path):
    epochs = range(1, len(train_losses) + 1)  # יצירת ציר X לפי מספר האפוקים

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(train_losses, label='Training Loss', marker='o')
    ax1.plot(val_losses, label='Validation Loss', marker='s')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_xticks(list(epochs))  # הצגת מספרי אפוק שלמים בציר X
    ax1.legend()
    ax1.grid(True)
    
    # Plot accuracies
    ax2.plot(train_accs, label='Training Accuracy', marker='o')
    ax2.plot(val_accs, label='Validation Accuracy', marker='s')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_xticks(list(epochs))
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# -------------------- Main Training Function --------------------
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                device, num_epochs, run_idx, start_epoch=0, resume_training=False):
    # מגדירים את הנתיב לפני הכול
    checkpoint_path = f'best_model_run_{run_idx + 1}.pth'
    best_val_acc = 0.0

    # אם מופעל resume, נטען גם את ההיסטוריה מה־checkpoint הקודם
    if resume_training and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        train_losses = ckpt.get('train_losses', [])
        val_losses   = ckpt.get('val_losses',   [])
        train_accs   = ckpt.get('train_accs',   [])
        val_accs     = ckpt.get('val_accs',     [])
        best_val_acc = ckpt.get('val_acc', 0.0)
        start_epoch  = ckpt['epoch'] + 1
        logger.info(f"✅ נטענו {len(train_losses)} epochs; ממשיכים מאפוק {start_epoch + 1}")
    else:
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
    
    best_val_acc = 0.0
    best_model_path = f'best_model_run_{run_idx + 1}.pth'
    
    logger.info(f"Starting training for Run {run_idx + 1}")
    
    for epoch in range(start_epoch, num_epochs):
        logger.info(f'Epoch {epoch + 1}/{num_epochs}')
        
        # Training
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation
        val_loss, val_acc, val_predictions, val_targets = validate_epoch(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Calculate detailed metrics
        metrics = calculate_metrics(val_predictions, val_targets)
        
        logger.info(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        logger.info(f'Val Metrics - Precision: {metrics["precision"]:.4f}, Recall: {metrics["recall"]:.4f}, F1: {metrics["f1_score"]:.4f}')
        
        # Print detailed metrics every 2 epochs or at the last epoch
        if (epoch + 1) % 2 == 0 or epoch == num_epochs - 1:
            print_detailed_metrics(metrics, [full_dataset.idx_to_label[i] for i in range(len(full_dataset.labels))], epoch + 1)
        
        # Save best model
        if val_acc > best_val_acc:
           best_val_acc = val_acc
           ckpt_dict = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'val_loss': val_loss,
            'metrics': metrics,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accs': train_accs,
            'val_accs': val_accs
        }
        torch.save(ckpt_dict, best_model_path)
           
             
        logger.info(f'New best model saved with validation accuracy: {val_acc:.2f}%')
    
    # Plot training history
    print(f"Train losses : {train_losses}")
    print(f"Val losses : {val_losses}")
    print(f"Train accs : {train_accs}")
    print(f"Val accs : {val_accs}")
    print(f"epoch count: {len(train_losses)}")

    plot_training_history(train_losses, val_losses, train_accs, val_accs, 
                         f'training_history_run_{run_idx + 1}.png')
    
    # Generate confusion matrix for best epoch
    plot_confusion_matrix(val_targets, val_predictions, 
                         [full_dataset.idx_to_label[i] for i in range(len(full_dataset.labels))],
                         f'confusion_matrix_run_{run_idx + 1}.png')
    
    return train_losses, val_losses, train_accs, val_accs, best_val_acc, metrics

def generate_final_report(model, val_loader, device, class_names, run_idx):
    """Generate a comprehensive final report with all metrics"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    print(f"\n🔍 Generating Final Report for Run {run_idx + 1}...")
    
    with torch.no_grad():
        for data, target in tqdm(val_loader, desc="Final Evaluation"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    # Calculate comprehensive metrics
    final_metrics = calculate_metrics(all_predictions, all_targets)
    
    # Print detailed report
    print(f"\n📊 FINAL EVALUATION REPORT - RUN {run_idx + 1}")
    print_detailed_metrics(final_metrics, class_names)
    
    # Generate and save confusion matrix
    cm_path = f'final_confusion_matrix_run_{run_idx + 1}.png'
    plot_confusion_matrix(all_targets, all_predictions, class_names, cm_path)
    print(f"💾 Confusion matrix saved to: {cm_path}")
    
    return final_metrics

# -------------------- Data Augmentation --------------------
def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# -------------------- Main Execution --------------------
if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
 # -------------------- Paths --------------------
    csv_path = r"C:\CNN_Azure\Labeled_dataset\tags_resized\labeled_data.csv"
    root_dir = r"C:\CNN_Azure\Labeled_dataset\tags_resized"
 #---------------add flag-------------------------
    resume_training = True
    
 # -------------------- Parameters --------------------
    batch_size = 16
    num_repeats = 1
    num_epochs = 18  # Increased for better training
    learning_rate = 0.001  # Slightly increased
    weight_decay = 1e-4
    train_split = 0.8
    val_split = 0.2
    
    # -------------------- Device Setup --------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # -------------------- Load Dataset --------------------
    try:
        # Create transforms
        train_transform, val_transform = get_transforms()
        
        # Load full dataset with training transforms for initial loading
        full_dataset = ImageDataset(csv_path, root_dir, train_transform)
        
        # Split dataset
        train_size = int(train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        # Create separate datasets with appropriate transforms
        train_indices, val_indices = random_split(range(len(full_dataset)), [train_size, val_size])
        
        # Create training dataset
        train_dataset = ImageDataset(csv_path, root_dir, train_transform)
        train_subset = torch.utils.data.Subset(train_dataset, train_indices.indices)
        
        # Create validation dataset
        val_dataset = ImageDataset(csv_path, root_dir, val_transform)
        val_subset = torch.utils.data.Subset(val_dataset, val_indices.indices)
        
        # Create data loaders
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, 
                                num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, 
                              num_workers=0, pin_memory=True)
        
        logger.info(f"Training samples: {len(train_subset)}")
        logger.info(f"Validation samples: {len(val_subset)}")
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        exit(1)
    
    # Store results from all runs
    all_results = []
    
    # -------------------- Run Multiple Training Rounds --------------------
    for run_idx in range(num_repeats):
        logger.info(f"\n===== Training Round {run_idx + 1}/{num_repeats} =====")
        
        # Initialize model
        model = CustomCNN(num_classes=len(full_dataset.labels)).to(device)
        
        # Loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Try to load checkpoint
        checkpoint_path = f'best_model_run_{run_idx + 1}.pth'
        if resume_training and os.path.exists(checkpoint_path):
           checkpoint = torch.load(checkpoint_path, map_location=device)
           model.load_state_dict(checkpoint['model_state_dict'])
           optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
           start_epoch = checkpoint['epoch'] + 1
           logger.info(f"✅ Loaded checkpoint from epoch {start_epoch}")
        else:
           start_epoch = 0
           logger.info("Starting training from scratch (no checkpoint loaded)")        

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                        patience=3 )
        
        # Train the model
        train_losses, val_losses, train_accs, val_accs, best_val_acc, final_metrics = train_model(
            model, train_loader, val_loader, criterion, optimizer, scheduler, 
            device, num_epochs, run_idx, start_epoch, resume_training
        )
        
        # Load the best model for final evaluation
        best_model_path = f'best_model_run_{run_idx + 1}.pth'
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"📂 Loaded best model from epoch {checkpoint['epoch'] + 1}")
        
        # Generate comprehensive final report
        final_report_metrics = generate_final_report(model, val_loader, device, 
                                                   [full_dataset.idx_to_label[i] for i in range(len(full_dataset.labels))], 
                                                   run_idx)
        
        # Store results
        run_results = {
            'run': run_idx + 1,
            'best_val_acc': best_val_acc,
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'final_train_acc': train_accs[-1],
            'final_val_acc': val_accs[-1],
            'final_metrics': {
                'accuracy': final_report_metrics['accuracy'],
                'precision': final_report_metrics['precision'],
                'recall': final_report_metrics['recall'],
                'f1_score': final_report_metrics['f1_score']
            },
            'per_class_metrics': {
                'precision_per_class': final_report_metrics['precision_per_class'],
                'recall_per_class': final_report_metrics['recall_per_class'],
                'f1_per_class': final_report_metrics['f1_per_class']
            }
        }
        all_results.append(run_results)
        
        logger.info(f"Run {run_idx + 1} completed. Best validation accuracy: {best_val_acc:.2f}%")
    
    # -------------------- Final Results Summary --------------------
    logger.info("\n===== Final Results Summary =====")
    
    best_accuracies = [result['best_val_acc'] for result in all_results]
    final_accuracies = [result['final_metrics']['accuracy'] * 100 for result in all_results]
    final_precisions = [result['final_metrics']['precision'] for result in all_results]
    final_recalls = [result['final_metrics']['recall'] for result in all_results]
    final_f1_scores = [result['final_metrics']['f1_score'] for result in all_results]
    
    avg_accuracy = np.mean(final_accuracies)
    std_accuracy = np.std(final_accuracies)
    avg_precision = np.mean(final_precisions)
    avg_recall = np.mean(final_recalls)
    avg_f1 = np.mean(final_f1_scores)
    
    print("\n" + "="*80)
    print("🎯 COMPREHENSIVE FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"Average Final Accuracy:  {avg_accuracy:.2f}% ± {std_accuracy:.2f}%")
    print(f"Average Final Precision: {avg_precision:.4f}")
    print(f"Average Final Recall:    {avg_recall:.4f}")
    print(f"Average Final F1-Score:  {avg_f1:.4f}")
    print(f"Best Overall Accuracy:   {max(final_accuracies):.2f}%")
    print(f"Worst Overall Accuracy:  {min(final_accuracies):.2f}%")
    print("="*80)
    
    # Print individual run results
    print("\n📋 Individual Run Results:")
    print("-" * 80)
    print(f"{'Run':<5} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)
    for result in all_results:
        run_num = result['run']
        acc = result['final_metrics']['accuracy'] * 100
        prec = result['final_metrics']['precision']
        rec = result['final_metrics']['recall']
        f1 = result['final_metrics']['f1_score']
        print(f"{run_num:<5} {acc:<12.2f} {prec:<12.4f} {rec:<12.4f} {f1:<12.4f}")
    print("-" * 80)
    
    logger.info(f"Average final accuracy: {avg_accuracy:.2f}% ± {std_accuracy:.2f}%")
    logger.info(f"Best overall accuracy: {max(final_accuracies):.2f}%")
    
    # Save results to JSON
    with open('training_results.json', 'w') as f:
        json.dump({
            'summary': {
                'avg_accuracy': avg_accuracy,
                'std_accuracy': std_accuracy,
                'avg_precision': avg_precision,
                'avg_recall': avg_recall,
                'avg_f1_score': avg_f1,
                'max_accuracy': max(final_accuracies),
                'min_accuracy': min(final_accuracies),
                'max_precision': max(final_precisions),
                'max_recall': max(final_recalls),
                'max_f1_score': max(final_f1_scores)
            },
            'individual_runs': all_results,
            'parameters': {
                'batch_size': batch_size,
                'num_epochs': num_epochs,
                'learning_rate': learning_rate,
                'weight_decay': weight_decay,
                'num_repeats': num_repeats,
                'train_split': train_split,
                'val_split': val_split
            },
            'class_labels': full_dataset.labels
        }, 
        f, 
        indent=2,
        default= lambda o: o.item() if hasattr(o, 'item') else o
        )
    
    logger.info("✅ All training rounds completed successfully!")
    logger.info("📊 Results saved to training_results.json")
    logger.info("📈 Training plots saved as PNG files")