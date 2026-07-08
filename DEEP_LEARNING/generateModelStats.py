import ast
import os
from collections import defaultdict

import matplotlib.pyplot as plt

# ==========================================================
# CONFIG
# ==========================================================

LOG_FILE = "Train 7494_Logs_results.txt"
OUTPUT_DIR = "training_plots_recent"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# STORAGE
# ==========================================================

train_epoch = []
train_loss = []
grad_norm = []
learning_rate = []

eval_epoch = []
eval_loss = []
eval_iou = []
eval_pixel_acc = []

# ==========================================================
# READ LOG
# ==========================================================

with open(LOG_FILE, "r", encoding="utf-8") as f:
    lines = f.readlines()

for line in lines:

    line = line.strip()

    # Skip anything that isn't a dictionary
    if not line.startswith("{"):
        continue

    try:
        data = ast.literal_eval(line)
    except Exception:
        continue

    # -------------------------
    # Training entries
    # -------------------------
    if "loss" in data and "eval_loss" not in data:

        train_epoch.append(float(data.get("epoch")))
        train_loss.append(float(data.get("loss")))
        grad_norm.append(float(data.get("grad_norm")))
        learning_rate.append(float(data.get("learning_rate")))

    # -------------------------
    # Validation entries
    # -------------------------
    elif "eval_loss" in data:

        eval_epoch.append(float(data.get("epoch")))
        eval_loss.append(float(data.get("eval_loss")))
        eval_iou.append(float(data.get("eval_iou")))
        eval_pixel_acc.append(float(data.get("eval_pixel_accuracy")))

print(f"Training points : {len(train_loss)}")
print(f"Validation points: {len(eval_loss)}")

# ==========================================================
# Compute Average Training Loss Per Epoch
# ==========================================================

epoch_loss_dict = defaultdict(list)

for epoch, loss in zip(train_epoch, train_loss):
    epoch_number = int(epoch) + 1
    epoch_loss_dict[epoch_number].append(loss)

avg_train_epochs = []
avg_train_loss = []

for epoch in sorted(epoch_loss_dict.keys()):
    avg_train_epochs.append(epoch)
    avg_train_loss.append(
        sum(epoch_loss_dict[epoch]) / len(epoch_loss_dict[epoch])
    )

# ==========================================================
# Plot helper
# ==========================================================

def save_plot(x, y, xlabel, ylabel, title, filename):

    plt.figure(figsize=(9,5))

    plt.plot(
        x,
        y,
        linewidth=2,
        marker="o",
        markersize=4,
    )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

# ==========================================================
# Individual Plots
# ==========================================================

save_plot(
    train_epoch,
    train_loss,
    "Epoch",
    "Loss",
    "Training Loss",
    "training_loss.png",
)

save_plot(
    train_epoch,
    grad_norm,
    "Epoch",
    "Gradient Norm",
    "Gradient Norm",
    "gradient_norm.png",
)

save_plot(
    train_epoch,
    learning_rate,
    "Epoch",
    "Learning Rate",
    "Learning Rate Schedule",
    "learning_rate.png",
)

save_plot(
    eval_epoch,
    eval_loss,
    "Epoch",
    "Validation Loss",
    "Validation Loss",
    "validation_loss.png",
)

save_plot(
    eval_epoch,
    eval_iou,
    "Epoch",
    "IoU",
    "Validation IoU",
    "validation_iou.png",
)

save_plot(
    eval_epoch,
    eval_pixel_acc,
    "Epoch",
    "Pixel Accuracy",
    "Validation Pixel Accuracy",
    "validation_pixel_accuracy.png",
)

# ==========================================================
# Training vs Validation Loss
# ==========================================================

plt.figure(figsize=(10,6))

plt.plot(
    avg_train_epochs,
    avg_train_loss,
    marker="o",
    linewidth=2.5,
    markersize=6,
    label="Average Training Loss",
)

plt.plot(
    eval_epoch,
    eval_loss,
    marker="s",
    linewidth=2.5,
    markersize=6,
    label="Validation Loss",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_comparison.png"),
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# ==========================================================
# Validation Metrics
# ==========================================================

plt.figure(figsize=(10,6))

plt.plot(
    eval_epoch,
    eval_iou,
    marker="o",
    linewidth=2,
    markersize=5,
    label="IoU",
)

plt.plot(
    eval_epoch,
    eval_pixel_acc,
    marker="s",
    linewidth=2,
    markersize=5,
    label="Pixel Accuracy",
)

plt.xlabel("Epoch")
plt.ylabel("Metric")
plt.title("Validation Metrics")

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "validation_metrics.png"),
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("\nDone!")
print(f"Plots saved to: {OUTPUT_DIR}")