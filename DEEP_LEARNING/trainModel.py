# Train the model using segformer

import os
import numpy as np

from PIL import Image
import torch.nn.functional as F
import torch

from torch.utils.data import Dataset

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
    TrainingArguments,
    Trainer
)

# ======================================================
# CONFIG
# ======================================================

TRAIN_IMAGES = r"dataset/train/images"
TRAIN_MASKS  = r"dataset/train/masks"

VAL_IMAGES = r"dataset/val/images"
VAL_MASKS  = r"dataset/val/masks"

MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"

OUTPUT_DIR = "segformer_field_model"

NUM_CLASSES = 2

# ======================================================
# LABELS
# ======================================================

id2label = {
    0: "background",
    255: "field"
}

label2id = {
    "background": 0,
    "field": 255
}

# ======================================================
# IMAGE PROCESSOR
# ======================================================

processor = SegformerImageProcessor(
    do_reduce_labels=False
)

# ======================================================
# DATASET
# ======================================================

class FieldDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_dir = image_dir
        self.mask_dir = mask_dir

        self.files = sorted(
            [
                f
                for f in os.listdir(image_dir)
                if f.endswith(".png")
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        filename = self.files[idx]

        image_path = os.path.join(
            self.image_dir,
            filename
        )

        mask_path = os.path.join(
            self.mask_dir,
            filename
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        mask = np.array(
            Image.open(mask_path)
        )

        # Convert 255 -> 1 if needed
        mask = (mask > 0).astype(np.uint8)

        encoded = processor(
            image,
            segmentation_maps=mask,
            return_tensors="pt"
        )

        pixel_values = encoded["pixel_values"].squeeze()

        labels = encoded["labels"].squeeze()

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }

# ======================================================
# DATASETS
# ======================================================

train_dataset = FieldDataset(
    TRAIN_IMAGES,
    TRAIN_MASKS
)

val_dataset = FieldDataset(
    VAL_IMAGES,
    VAL_MASKS
)

print("Train:", len(train_dataset))
print("Val:", len(val_dataset))

# ======================================================
# MODEL
# ======================================================

model = SegformerForSemanticSegmentation.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

# ======================================================
# METRICS
# ======================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    logits = torch.from_numpy(logits)
    labels = torch.from_numpy(labels)

    # Model outputs logits
    if logits.ndim == 4:

        logits = F.interpolate(
            logits,
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        preds = logits.argmax(dim=1)

    # Trainer already argmaxed
    elif logits.ndim == 3:

        preds = F.interpolate(
            logits.unsqueeze(1).float(),
            size=labels.shape[-2:],
            mode="nearest",
        ).squeeze(1).long()

    else:
        raise ValueError(f"Unexpected logits shape: {logits.shape}")

    preds = preds.cpu().numpy()
    labels = labels.cpu().numpy()

    intersection = np.logical_and(
        preds == 1,
        labels == 1
    ).sum()

    union = np.logical_or(
        preds == 1,
        labels == 1
    ).sum()

    iou = intersection / union if union else 0

    pixel_acc = (preds == labels).mean()

    return {
        "iou": float(iou),
        "pixel_accuracy": float(pixel_acc),
    }
# ======================================================
# TRAINING
# ======================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    learning_rate=5e-5,

    per_device_train_batch_size=4,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=1,

    num_train_epochs=30,

    eval_strategy="epoch",
    save_strategy="epoch",

    logging_steps=20,

    load_best_model_at_end=True,

    fp16=True,

    eval_accumulation_steps=1,
    torch_empty_cache_steps=1,

    dataloader_num_workers=0,
    dataloader_pin_memory=False,

    save_total_limit=2,

    prediction_loss_only=False
)
# ======================================================
# TRAINER
# ======================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# ======================================================
# TRAIN
# ======================================================

trainer.train()

# ======================================================
# SAVE
# ======================================================

trainer.save_model(
    OUTPUT_DIR
)

processor.save_pretrained(
    OUTPUT_DIR
)

print(
    "Model saved:",
    OUTPUT_DIR
)