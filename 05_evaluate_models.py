
import pandas as pd
import torch
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from transformers import BertTokenizerFast, BertForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "processed"
BERT_DIR = BASE_DIR / "models" / "bert"
BASELINE_DIR = BASE_DIR / "models" / "baseline"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 8

# ==========================================
# 2. LOAD TEST DATASET
# ==========================================

print("\nLoading test dataset...")

test_data = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_data["content"].fillna("").astype(str).tolist()
y_test = test_data["label"].astype(int).tolist()

print("Testing articles:", len(X_test))
print("REAL articles:", y_test.count(0))
print("FAKE articles:", y_test.count(1))

# ==========================================
# 3. LOAD BERT MODEL
# ==========================================

print("\nLoading BERT model...")

tokenizer = BertTokenizerFast.from_pretrained(BERT_DIR)

bert_model = BertForSequenceClassification.from_pretrained(
    BERT_DIR
)

bert_model.to(DEVICE)
bert_model.eval()

print("BERT model loaded!")

# ==========================================
# 4. BERT PREDICTIONS
# ==========================================

print("\nGenerating BERT predictions...")

bert_predictions = []

for start in range(0, len(X_test), BATCH_SIZE):

    batch_texts = X_test[start:start + BATCH_SIZE]

    inputs = tokenizer(
        batch_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = bert_model(**inputs)

    predictions = torch.argmax(
        outputs.logits,
        dim=1
    ).cpu().tolist()

    bert_predictions.extend(predictions)

    completed = min(start + BATCH_SIZE, len(X_test))

    if completed % 400 == 0 or completed == len(X_test):
        print(f"BERT processed: {completed}/{len(X_test)}")

print("BERT predictions completed!")

# ==========================================
# 5. LOAD LOGISTIC REGRESSION
# ==========================================

print("\nLoading Logistic Regression model...")

vectorizer = joblib.load(
    BASELINE_DIR / "tfidf_vectorizer.pkl"
)

logistic_model = joblib.load(
    BASELINE_DIR / "logistic_regression.pkl"
)

print("Baseline model loaded!")

# ==========================================
# 6. LOGISTIC REGRESSION PREDICTIONS
# ==========================================

print("\nGenerating Logistic Regression predictions...")

X_test_tfidf = vectorizer.transform(X_test)

baseline_predictions = logistic_model.predict(
    X_test_tfidf
).astype(int).tolist()

print("Baseline predictions completed!")

# ==========================================
# 7. CALCULATE METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        )
    }


bert_metrics = calculate_metrics(
    y_test, bert_predictions
)

baseline_metrics = calculate_metrics(
    y_test, baseline_predictions
)

comparison = pd.DataFrame([
    {
        "Model": "BERT",
        **bert_metrics
    },
    {
        "Model": "TF-IDF + Logistic Regression",
        **baseline_metrics
    }
])

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# ==========================================
# 8. CLASSIFICATION REPORTS
# ==========================================

bert_report = classification_report(
    y_test,
    bert_predictions,
    labels=[0, 1],
    target_names=["REAL", "FAKE"],
    zero_division=0
)

baseline_report = classification_report(
    y_test,
    baseline_predictions,
    labels=[0, 1],
    target_names=["REAL", "FAKE"],
    zero_division=0
)

with open(
    OUTPUT_DIR / "classification_reports.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("========== BERT CLASSIFICATION REPORT ==========\n")
    file.write(bert_report)

    file.write("\n\n========== LOGISTIC REGRESSION REPORT ==========\n")
    file.write(baseline_report)

print("\nBERT Classification Report:")
print(bert_report)

print("\nLogistic Regression Classification Report:")
print(baseline_report)

# ==========================================
# 9. CONFUSION MATRICES
# ==========================================

bert_cm = confusion_matrix(
    y_test, bert_predictions, labels=[0, 1]
)

baseline_cm = confusion_matrix(
    y_test, baseline_predictions, labels=[0, 1]
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    bert_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["REAL", "FAKE"],
    yticklabels=["REAL", "FAKE"],
    ax=axes[0]
)

axes[0].set_title("BERT Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(
    baseline_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["REAL", "FAKE"],
    yticklabels=["REAL", "FAKE"],
    ax=axes[1]
)

axes[1].set_title("Logistic Regression Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_confusion_matrices.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. COMPARISON CHART
# ==========================================

comparison.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1.05)
)

plt.title("BERT vs Logistic Regression Performance")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison_chart.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

predictions_df = pd.DataFrame({
    "Actual_Label": y_test,
    "BERT_Prediction": bert_predictions,
    "Logistic_Regression_Prediction": baseline_predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

print("\n====================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("====================================")

print("\nGenerated files:")
print("1. model_comparison.csv")
print("2. classification_reports.txt")
print("3. model_confusion_matrices.png")
print("4. model_comparison_chart.png")
print("5. test_predictions.csv")

print("\nOutput folder:", OUTPUT_DIR)
