import json
import matplotlib.pyplot as plt

# טען את הקובץ שנשמר
with open('training_results.json') as f:
    data = json.load(f)

# בנה את רשימות האפוקים
train_losses = [r['final_train_loss'] for r in data['individual_runs']]
val_losses   = [r['final_val_loss']   for r in data['individual_runs']]
train_accs   = [r['final_train_acc']  for r in data['individual_runs']]
val_accs     = [r['final_val_acc']    for r in data['individual_runs']]

def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(train_losses, label='Training Loss', marker='o')
    ax1.plot(val_losses,   label='Validation Loss', marker='s')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_xticks(list(epochs))
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(train_accs, label='Training Accuracy', marker='o')
    ax2.plot(val_accs,   label='Validation Accuracy', marker='s')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_xticks(list(epochs))
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()

if __name__ == "__main__":
    # לוודא שיש מספיק נקודות בגרף
    print(f"Found {len(train_losses)} epochs")

    # צור גרף מתוך הנתונים ב־JSON
    plot_training_history(
        train_losses, val_losses,
        train_accs,   val_accs,
        'training_history_from_json.png'
    )
    print("✅ Plot saved to 'training_history_from_json.png'")
