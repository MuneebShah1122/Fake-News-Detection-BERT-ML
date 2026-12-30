
import os
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "bert"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_NAME = "bert-base-uncased"

MAX_LENGTH = 256
BATCH_SIZE = 2
EPOCHS = 2
LEARNING_RATE = 2e-5
GRADIENT_ACCUMULATION = 8

DEVICE = torch.device("cpu")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(4)

# ==========================================
# 2. REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Device:", DEVICE)
print("Loading datasets...")

train_data = pd.read_csv(DATA_DIR / "train.csv")
validation_data = pd.read_csv(DATA_DIR / "validation.csv")

print("Training articles:", len(train_data))
print("Validation articles:", len(validation_data))

# ==========================================
# 3. DATASET CLASS
# ==========================================

class NewsDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["content"].fillna("").astype(str).tolist()
        self.labels = dataframe["label"].astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return {
            "text": self.texts[index],
            "label": self.labels[index]
        }


# ==========================================
# 4. TOKENIZER
# ==========================================

print("\nLoading BERT tokenizer...")

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


def collate_fn(batch):

    texts = [item["text"] for item in batch]
    labels = [item["label"] for item in batch]

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded["labels"] = torch.tensor(labels, dtype=torch.long)

    return encoded


train_dataset = NewsDataset(train_data)
validation_dataset = NewsDataset(validation_data)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)

# ==========================================
# 5. LOAD BERT MODEL
# ==========================================

print("\nLoading pretrained BERT model...")

model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(DEVICE)

# ==========================================
# 6. OPTIMIZER AND SCHEDULER
# ==========================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

updates_per_epoch = math.ceil(
    len(train_loader) / GRADIENT_ACCUMULATION
)

total_training_steps = updates_per_epoch * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(total_training_steps * 0.1),
    num_training_steps=total_training_steps
)

# ==========================================
# 7. VALIDATION FUNCTION
# ==========================================

def evaluate_model():

    model.eval()

    predictions = []
    actual_labels = []

    total_loss = 0

    with torch.no_grad():

        for batch in validation_loader:

            labels = batch.pop("labels").to(DEVICE)
            batch = {key: value.to(DEVICE) for key, value in batch.items()}

            outputs = model(**batch, labels=labels)

            total_loss += outputs.loss.item()

            predicted = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(actual_labels, predictions)
    precision = precision_score(
        actual_labels, predictions, zero_division=0
    )
    recall = recall_score(
        actual_labels, predictions, zero_division=0
    )
    f1 = f1_score(
        actual_labels, predictions, zero_division=0
    )

    average_loss = total_loss / len(validation_loader)

    return (
        accuracy,
        precision,
        recall,
        f1,
        average_loss,
        actual_labels,
        predictions
    )


# ==========================================
# 8. TRAINING LOOP
# ==========================================

best_f1 = 0.0

print("\nStarting BERT training...")
print("This may take several hours on your CPU.")

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    running_loss = 0.0

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    for step, batch in enumerate(train_loader):

        labels = batch.pop("labels").to(DEVICE)

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        outputs = model(**batch, labels=labels)

        loss = outputs.loss
        running_loss += loss.item()

        (loss / GRADIENT_ACCUMULATION).backward()

        should_update = (
            (step + 1) % GRADIENT_ACCUMULATION == 0
            or (step + 1) == len(train_loader)
        )

        if should_update:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % 500 == 0:

            print(
                f"Epoch {epoch + 1} | "
                f"Batch {step + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    average_training_loss = running_loss / len(train_loader)

    print("\nTraining loss:", round(average_training_loss, 4))
    print("Evaluating validation dataset...")

    (
        accuracy,
        precision,
        recall,
        f1,
        validation_loss,
        actual,
        predicted
    ) = evaluate_model()

    print("\nValidation Results:")
    print("Accuracy: ", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:   ", round(recall, 4))
    print("F1 Score: ", round(f1, 4))
    print("Loss:     ", round(validation_loss, 4))

    # Save the best model based on validation F1

    if f1 > best_f1:

        best_f1 = f1

        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)

        print("\nBest BERT model saved successfully!")

    # Save a checkpoint after every epoch

    checkpoint_dir = MODEL_DIR / f"checkpoint_epoch_{epoch + 1}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    print("Epoch checkpoint saved:", checkpoint_dir)


# ==========================================
# 9. FINAL VALIDATION REPORT
# ==========================================

print("\n========== FINAL BERT VALIDATION RESULTS ==========")

# Load the best saved model before reporting

model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(DEVICE)

(
    accuracy,
    precision,
    recall,
    f1,
    validation_loss,
    actual,
    predicted
) = evaluate_model()

print("Accuracy: ", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:   ", round(recall, 4))
print("F1 Score: ", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)

# Save metrics

metrics = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "validation_loss": validation_loss
}])

metrics.to_csv(
    OUTPUT_DIR / "bert_metrics.csv",
    index=False
)

# Save confusion matrix

cm = confusion_matrix(actual, predicted, labels=[0, 1])

pd.DataFrame(
    cm,
    index=["Actual REAL", "Actual FAKE"],
    columns=["Predicted REAL", "Predicted FAKE"]
).to_csv(OUTPUT_DIR / "bert_confusion_matrix.csv")

print("\nBERT training completed!")
print("Model saved in:", MODEL_DIR)
print("Metrics saved in:", OUTPUT_DIR)
