
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
MODEL_DIR = BASE_DIR / "models" / "baseline"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("Loading processed datasets...")

train_data = pd.read_csv(DATA_DIR / "train.csv")
val_data = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_data["content"].fillna("")
y_train = train_data["label"]

X_val = val_data["content"].fillna("")
y_val = val_data["label"]

print("Training articles:", len(X_train))
print("Validation articles:", len(X_val))


# ==========================================
# 3. TF-IDF VECTORIZATION
# ==========================================

print("\nConverting text into TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("Training feature shape:", X_train_tfidf.shape)
print("Validation feature shape:", X_val_tfidf.shape)


# ==========================================
# 4. TRAIN LOGISTIC REGRESSION
# ==========================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("Baseline model training completed!")


# ==========================================
# 5. VALIDATION PREDICTIONS
# ==========================================

print("\nGenerating validation predictions...")

y_pred = model.predict(X_val_tfidf)


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val, y_pred, zero_division=0
)

recall = recall_score(
    y_val, y_pred, zero_division=0
)

f1 = f1_score(
    y_val, y_pred, zero_division=0
)

print("\n========== BASELINE RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)


# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["REAL", "FAKE"],
    yticklabels=["REAL", "FAKE"]
)

plt.title("TF-IDF + Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "baseline_confusion_matrix.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

joblib.dump(
    model,
    MODEL_DIR / "logistic_regression.pkl"
)


# ==========================================
# 9. SAVE METRICS
# ==========================================

metrics = {
    "Model": "TF-IDF + Logistic Regression",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "baseline_metrics.csv",
    index=False
)

print("\nModel and metrics saved successfully!")

print("Model folder:", MODEL_DIR)
print("Output folder:", OUTPUT_DIR)

print("\nBaseline training completed!")
