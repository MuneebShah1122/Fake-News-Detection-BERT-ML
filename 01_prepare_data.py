
import pandas as pd
import re
import html
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FAKE_PATH = BASE_DIR / "data" / "raw" / "Fake.csv"
TRUE_PATH = BASE_DIR / "data" / "raw" / "True.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("Loading datasets...")

fake = pd.read_csv(FAKE_PATH)
real = pd.read_csv(TRUE_PATH)

# Labels
fake["label"] = 1
real["label"] = 0

# Combine datasets
data = pd.concat(
    [fake, real],
    ignore_index=True
)

print("Total articles loaded:", len(data))


# ==========================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================

required_columns = ["title", "text"]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )


# ==========================================
# 4. REMOVE EMPTY VALUES
# ==========================================

print("\nRemoving empty records...")

data = data.dropna(
    subset=["title", "text"]
).copy()

data["title"] = data["title"].astype(str)
data["text"] = data["text"].astype(str)

data = data[
    (data["title"].str.strip() != "") &
    (data["text"].str.strip() != "")
].copy()

print("Records remaining:", len(data))


# ==========================================
# 5. TEXT CLEANING
# ==========================================

def clean_text(text):

    text = html.unescape(str(text))

    # Remove Reuters dateline
    text = re.sub(
        r"^\s*[A-Z][A-Z\s,.'’-]{1,60}\s+\(Reuters\)\s*-\s*",
        "",
        text
    )

    # Remove Reuters mentions
    text = re.sub(
        r"\bReuters\b",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


print("\nCleaning article text...")

data["title"] = data["title"].apply(clean_text)
data["text"] = data["text"].apply(clean_text)


# ==========================================
# 6. COMBINE HEADLINE AND BODY
# ==========================================

data["content"] = (
    data["title"] + " " + data["text"]
).str.strip()


# ==========================================
# 7. REMOVE EMPTY ARTICLES
# ==========================================

data = data[
    data["content"].str.len() > 0
].copy()


# ==========================================
# 8. REMOVE DUPLICATES
# ==========================================

print("\nRemoving duplicate articles...")

data["duplicate_key"] = (
    data["content"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

before = len(data)

data = data.drop_duplicates(
    subset=["duplicate_key"]
).copy()

print("Duplicates removed:", before - len(data))

data = data.drop(columns=["duplicate_key"])


# ==========================================
# 9. KEEP NECESSARY COLUMNS
# ==========================================

data = data[
    ["title", "text", "content", "label"]
].copy()


# ==========================================
# 10. SHUFFLE DATA
# ==========================================

data = data.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ==========================================
# 11. SPLIT DATASET
# ==========================================

X = data[["title", "text", "content"]]
y = data["label"]

# 70% training, 30% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# ==========================================
# 12. CREATE FINAL DATAFRAMES
# ==========================================

train_data = X_train.copy()
train_data["label"] = y_train

val_data = X_val.copy()
val_data["label"] = y_val

test_data = X_test.copy()
test_data["label"] = y_test


# ==========================================
# 13. SAVE PROCESSED DATA
# ==========================================

data.to_csv(
    OUTPUT_DIR / "all_cleaned.csv",
    index=False
)

train_data.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_data.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)


# ==========================================
# 14. DISPLAY RESULTS
# ==========================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Total cleaned articles:", len(data))

print("\nTraining articles:", len(train_data))
print("Validation articles:", len(val_data))
print("Testing articles:", len(test_data))

print("\nLabel distribution:")

print(
    data["label"].value_counts().rename(
        index={
            0: "REAL",
            1: "FAKE"
        }
    )
)

print("\n========== SPLIT DISTRIBUTION ==========")

for name, dataset in [
    ("Training", train_data),
    ("Validation", val_data),
    ("Testing", test_data)
]:
    print(f"\n{name}:")
    print(
        dataset["label"].value_counts().rename(
            index={0: "REAL", 1: "FAKE"}
        )
    )

print("\nSample processed article:")
print(data["content"].iloc[0][:500])

print("\nPreprocessing completed successfully!")
print("Files saved at:", OUTPUT_DIR)







# ==========================================
# 8. REMOVE DUPLICATES
# ==========================================

print("\nRemoving duplicate articles...")

data["duplicate_key"] = (
    data["content"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

before = len(data)

# Identify articles appearing with conflicting labels
label_counts = data.groupby(
    "duplicate_key"
)["label"].nunique()

conflicting_keys = label_counts[
    label_counts > 1
].index

data = data[
    ~data["duplicate_key"].isin(conflicting_keys)
].copy()

# Remove remaining duplicates
data = data.drop_duplicates(
    subset=["duplicate_key"]
).copy()

print("Total records removed:", before - len(data))

data = data.drop(columns=["duplicate_key"])