# Fake News Detection Using BERT and Machine Learning

\<p align="center">   \<b>An AI-powered Fake News Classification System using NLP, BERT, and Traditional Machine Learning\</b> \</p>

## 📌 Project Overview

This project is an AI-powered Fake News Detection System developed using Natural Language Processing (NLP), traditional Machine Learning, and Transformer-based deep learning.

The system analyzes news article text and classifies it into two categories:

- **REAL** – Authentic news article.
- **FAKE** – Fake or misleading news article.

Two machine learning approaches are implemented and compared: TF-IDF with Logistic Regression and a fine-tuned BERT model.

An interactive Gradio interface allows users to enter news text and receive predictions from the trained models.

## 🎯 Project Objectives

- Develop an automated fake news classification system.
- Apply NLP techniques to process news articles.
- Implement traditional machine learning using TF-IDF and Logistic Regression.
- Fine-tune a BERT model for text classification.
- Compare traditional ML and transformer-based approaches.
- Build an interactive interface for real-time predictions.

## 🛠️ Technologies & Tools

| Technology                | Purpose                           |
| ------------------------- | --------------------------------- |
| Python                    | Main programming language         |
| BERT                      | Deep learning text classification |
| PyTorch                   | Deep learning framework           |
| Hugging Face Transformers | BERT implementation               |
| Scikit-learn              | Machine learning and evaluation   |
| TF-IDF                    | Text feature extraction           |
| Logistic Regression       | Baseline classification model     |
| Pandas                    | Data processing                   |
| NumPy                     | Numerical operations              |
| Gradio                    | Interactive web interface         |
| Google Colab              | Model training                    |

## 🧠 Models Implemented

### 1. TF-IDF + Logistic Regression

A traditional machine learning approach that:

- Converts news text into numerical features using TF-IDF.
- Trains a Logistic Regression classifier.
- Predicts whether an article is REAL or FAKE.

### 2. BERT-Based Classification

A transformer-based deep learning approach that:

- Uses a pre-trained BERT architecture.
- Fine-tunes the model on the fake news dataset.
- Processes contextual relationships within news text.
- Generates REAL or FAKE predictions.

## 📊 Dataset

The project uses a news article dataset containing authentic and fake news samples.

Dataset distribution in the initial version:

| Category  | Number of Articles |
| --------- | -----------------: |
| Fake News |             23,481 |
| Real News |             21,417 |
| Total     |             44,898 |

The dataset is cleaned and preprocessed before model training.

## ⚙️ Project Workflow

1. Data collection and loading.
2. Text cleaning and preprocessing.
3. Dataset preparation and splitting.
4. TF-IDF feature extraction.
5. Logistic Regression model training.
6. BERT fine-tuning.
7. Model evaluation and comparison.
8. Interactive prediction using Gradio.

## 📂 Project Structure

```text
Fake-News-Detection-BERT-ML/
│
├── app.py
├── requirements.txt
│
├── models/
│   └── bert/
│
├── data/
│
├── screenshots/
│
├── 01_data_preprocessing.py
├── 02_baseline_model.py
├── 03_train_bert.py
├── 04_test_bert.py
├── 05_evaluate_models.py
│
└── README.md
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MuneebShah1122/Fake-News-Detection-BERT-ML.git
```

### 2. Navigate to the Project Folder

```bash
cd Fake-News-Detection-BERT-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

**Note:** The trained model files and required datasets must be available in their expected locations before running the application.

## 📈 Model Evaluation

The project evaluates both models using classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The baseline Logistic Regression model achieved approximately **98.5% accuracy** in one of the recorded evaluations.

The BERT model also achieved very high validation performance during training. However, validation results and local testing results differed, highlighting the importance of evaluating model generalization and checking for data leakage.

## 🖥️ Application Interface

The Gradio application allows users to:

- Enter a news article or headline.
- Run predictions using BERT.
- Compare predictions with Logistic Regression.
- View classification results and confidence scores.

Add your actual application screenshots in the `screenshots/` folder.

## 🔍 Key Learning Outcomes

- Natural Language Processing (NLP).
- Transformer architecture and BERT fine-tuning.
- Traditional machine learning classification.
- Text preprocessing and feature extraction.
- Model evaluation and performance comparison.
- Building interactive AI applications.
- Python-based end-to-end ML development.

## 🔮 Future Improvements

- Integrate larger and more diverse news datasets.
- Improve model generalization.
- Add explainable AI techniques.
- Deploy the application online.
- Improve prediction reliability on unseen news sources.

## 👨‍💻 Author

**Syed Muneeb Shah**

Computer Engineering Graduate | AI & Machine Learning | Data Analytics | Python

- GitHub: [MuneebShah1122](https://github.com/MuneebShah1122)

---

⭐ If you find this project interesting, feel free to explore the repository and contribute!
