
import torch
from transformers import BertTokenizerFast, BertForSequenceClassification

MODEL_PATH = "models/bert"

print("Loading BERT tokenizer...")
tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)

print("Loading trained BERT model...")
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

device = torch.device("cpu")
model.to(device)

print("BERT model loaded successfully!")


def predict_news(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)
    prediction = torch.argmax(probabilities, dim=1).item()

    label = "FAKE" if prediction == 1 else "REAL"
    confidence = probabilities[0][prediction].item() * 100

    print("\nPrediction:", label)
    print(f"Confidence: {confidence:.2f}%")


sample_news = """
The government announced a new economic development
program to support businesses and create employment.
"""

predict_news(sample_news)
