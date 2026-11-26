# SMS Spam Classification Pipeline

A machine learning pipeline for classifying SMS messages as **Spam** or **Ham** (Non-Spam).
Replicated and modernized from the RapidMiner Process (`MiniProject_2.xml`) into clean, modular Python code using **scikit-learn Pipeline**.

---

## 📌 Project Architecture

```mermaid
flowchart TD
    A["Raw Dataset (SMSSpamCollection.csv)"] --> B["Compute Length Stats Before (Result 2)"]
    A --> C["Remove Duplicates (Message Column)"]
    C --> D["Compute Length Stats After (Result 1)"]
    C --> E["Stratified Train/Test Split (80% / 20%, Seed=1992)"]
    E --> F["Naive Bayes Pipeline: TF-IDF -> MultinomialNB (Result 3)"]
    E --> G["Linear SVM Pipeline: TF-IDF -> LinearSVC (Result 4)"]
    G --> H["Save Trained Pipeline (svm_spam_pipeline.joblib)"]
```

---

## 📊 RapidMiner Mapping & Benchmark Results

All results replicate the original RapidMiner process outputs:

| RapidMiner Sink | Component | Accuracy | Precision (spam) | Recall (spam) | F1-Score (spam) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Result 1** | Stats After Deduplication | - | - | - | - |
| **Result 2** | Stats Before Deduplication | - | - | - | - |
| **Result 3** | Naive Bayes Pipeline | 96.43% | 100.00% | 71.76% | 83.56% |
| **Result 4** | **Linear SVM Pipeline** | **98.84%** | **97.60%** | **93.13%** | **95.31%** |

---

## 📂 Project Structure

```text
sms-spam-classification/
├── data/
│   └── SMSSpamCollection.csv        # Dataset
├── rapidminer/
│   └── MiniProject_2.xml            # Original RapidMiner Process
├── pipeline.py                      # Main End-to-End Pipeline
├── requirements.txt                 # Dependencies
├── .gitignore                       # Git ignore configuration
└── README.md                        # Documentation
```

---

## 🚀 Quick Start

### 1. Installation
Clone the repository and install required packages:

```bash
git clone <YOUR_REPO_URL>
cd sms-spam-classification
pip install -r requirements.txt
```

### 2. Run the Pipeline
```bash
python pipeline.py
```
*(Optionally provide custom dataset path: `python pipeline.py "path/to/data.csv"`)*

### 3. Using the Trained Pipeline in Production (Inference)
```python
import joblib

# Load the saved pipeline
pipeline = joblib.load("svm_spam_pipeline.joblib")

# Predict raw text directly!
messages = [
    "Hello! Are we meeting for coffee today?",
    "WINNER! Claim your £1,000 cash voucher now by replying to this SMS."
]
predictions = pipeline.predict(messages)
print(predictions)  # ['ham', 'spam']
```
