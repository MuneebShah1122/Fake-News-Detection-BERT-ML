
import torch
import gradio as gr
import joblib

from transformers import BertTokenizerFast, BertForSequenceClassification

# ==============================
# 1. LOAD BERT MODEL
# ==============================

print("Loading BERT model...")

MODEL_PATH = "models/bert"

tokenizer = BertTokenizerFast.from_pretrained(MODEL_PATH)

bert_model = BertForSequenceClassification.from_pretrained(
    MODEL_PATH
)

bert_model.eval()
bert_model.to("cpu")

print("BERT model loaded!")

# ==============================
# 2. LOAD BASELINE MODEL
# ==============================

print("Loading Logistic Regression model...")

vectorizer = joblib.load(
    "models/baseline/tfidf_vectorizer.pkl"
)

logistic_model = joblib.load(
    "models/baseline/logistic_regression.pkl"
)

print("Baseline model loaded!")

# ==============================
# 3. PREDICTION FUNCTION
# ==============================

def predict_news(news_text):

    if not news_text or not news_text.strip():
        return "Please enter a news article.", None, None, None

    # BERT prediction
    inputs = tokenizer(
        news_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = bert_model(**inputs)

    bert_probabilities = torch.softmax(
        outputs.logits, dim=1
    )[0]

    bert_index = torch.argmax(bert_probabilities).item()

    bert_label = "FAKE" if bert_index == 1 else "REAL"

    bert_confidence = float(
        bert_probabilities[bert_index].item() * 100
    )

    # Logistic Regression prediction
    transformed_text = vectorizer.transform([news_text])

    baseline_prediction = logistic_model.predict(
        transformed_text
    )[0]

    baseline_probabilities = logistic_model.predict_proba(
        transformed_text
    )[0]

    baseline_index = list(logistic_model.classes_).index(
        baseline_prediction
    )

    baseline_label = (
        "FAKE" if int(baseline_prediction) == 1 else "REAL"
    )

    baseline_confidence = float(
        baseline_probabilities[baseline_index] * 100
    )

    # Return results
    return (
        "Analysis completed successfully!",
        bert_label,
        f"{bert_confidence:.2f}%",
        baseline_label,
        f"{baseline_confidence:.2f}%"
    )


# ==============================
# 4. GRADIO INTERFACE
# ==============================

with gr.Blocks(title="Fake News Detection System") as demo:

    gr.Markdown(
        """
        # Fake News Detection System

        ### BERT vs TF-IDF + Logistic Regression

        Enter a news article below to compare predictions
        from two machine learning models.
        """
    )

    news_input = gr.Textbox(
        label="Enter News Article",
        placeholder="Paste your news article here...",
        lines=10
    )

    analyze_button = gr.Button(
        "Analyze News",
        variant="primary"
    )

    status = gr.Textbox(
        label="Status",
        interactive=False
    )

    gr.Markdown("## BERT Model Results")

    bert_prediction = gr.Textbox(
        label="BERT Prediction",
        interactive=False
    )

    bert_confidence = gr.Textbox(
        label="BERT Confidence",
        interactive=False
    )

    gr.Markdown("## Logistic Regression Results")

    baseline_prediction = gr.Textbox(
        label="Logistic Regression Prediction",
        interactive=False
    )

    baseline_confidence = gr.Textbox(
        label="Logistic Regression Confidence",
        interactive=False
    )

    analyze_button.click(
        fn=predict_news,
        inputs=news_input,
        outputs=[
            status,
            bert_prediction,
            bert_confidence,
            baseline_prediction,
            baseline_confidence
        ]
    )

    gr.Markdown(
        """
        ---
        **Disclaimer:** This application provides predictions
        based on patterns learned from its training dataset.
        It does not verify facts or guarantee whether an
        article is true or false. Always consult reliable
        independent sources.
        """
    )


# ==============================
# 5. LAUNCH APPLICATION
# ==============================

if __name__ == "__main__":
    demo.launch()
