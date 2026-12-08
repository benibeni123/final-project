import matplotlib.pyplot as plt
import json

# Load training results
with open('cnn_training.log', 'r') as f:
    data = json.load(f)

# Use data from run 1
run_data = data['individual_runs'][0]

# Get values up to epoch 7
train_losses = run_data.get('train_losses', [])[:7]
val_losses = run_data.get('val_losses', [])[:7]
train_accs = run_data.get('train_accs', [])[:7]
val_accs = run_data.get('val_accs', [])[:7]

# Plot Loss
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', marker='o')
plt.plot(val_losses, label='Val Loss', marker='s')
plt.title('Loss up to Epoch 7')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

# Plot Accuracy
plt.subplot(1, 2, 2)
plt.plot(train_accs, label='Train Accuracy', marker='o')
plt.plot(val_accs, label='Val Accuracy', marker='s')
plt.title('Accuracy up to Epoch 7')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('plot_up_to_epoch7.png')
plt.show()
