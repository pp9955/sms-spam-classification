import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib


def select_data_file():
    """
    Locates the dataset file:
      1. Command line argument: python pipeline.py [path_to_data]
      2. 'data/SMSSpamCollection.csv' relative to project root
      3. File Dialog (GUI) / Fallback input
    """
    if len(sys.argv) > 1:
        arg_path = sys.argv[1].strip('"').strip("'")
        if os.path.isdir(arg_path):
            for fname in ['SMSSpamCollection.csv', 'SMSSpamCollection', 'SMSSpamCollection.txt']:
                candidate = os.path.join(arg_path, fname)
                if os.path.exists(candidate):
                    return candidate
        if os.path.exists(arg_path):
            return arg_path

    # Check relative to script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "data", "SMSSpamCollection.csv"),
        os.path.join(script_dir, "SMSSpamCollection.csv"),
        r"c:\Users\arson\Downloads\SMSSpamCollection.csv"
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    # GUI File Picker Dialog
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        selected = filedialog.askopenfilename(
            title="Please select SMS dataset file (CSV/TXT)",
            filetypes=[("Data files", "*.csv *.txt *.tsv"), ("All files", "*.*")]
        )
        root.destroy()
        if selected and os.path.exists(selected):
            return selected
    except Exception:
        pass

    user_input = input("Enter path to dataset: ").strip().strip('"').strip("'")
    if os.path.exists(user_input):
        return user_input

    raise FileNotFoundError("Dataset file not found.")


def main():
    file_path = select_data_file()
    work_dir = os.path.dirname(os.path.abspath(file_path))

    print("=" * 60)
    print(f"[Workspace] Directory : {work_dir}")
    print(f"[Data File] Dataset   : {file_path}")
    print("=" * 60)

    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
        if 'Label' not in df.columns:
            df = pd.read_csv(file_path, sep='\t', names=['Label', 'Message'])
    except Exception:
        df = pd.read_csv(file_path, sep='\t', names=['Label', 'Message'])

    print(f"Loaded: {len(df)} rows")
    print(f"Class Distribution:\n{df['Label'].value_counts()}\n")

    # Result 2: Stats Before Deduplication
    df['len_before'] = df['Message'].astype(str).str.len()
    print("=" * 60)
    print("[Result 2] Stats Before Deduplication (Average, Min, Max by Label):")
    print(df.groupby('Label')['len_before'].agg(average='mean', minimum='min', maximum='max').reset_index().to_string(index=False))

    # Remove Duplicates on Message
    df_clean = df.drop_duplicates(subset=['Message']).copy()
    removed = len(df) - len(df_clean)
    print(f"\n[Deduplication] Removed {removed} duplicates (Remaining: {len(df_clean)} rows)")

    # Result 1: Stats After Deduplication
    df_clean['len_after'] = df_clean['Message'].astype(str).str.len()
    print("\n[Result 1] Stats After Deduplication (Average, Min, Max by Label):")
    print(df_clean.groupby('Label')['len_after'].agg(average='mean', minimum='min', maximum='max').reset_index().to_string(index=False))
    print("=" * 60)

    # 2. Split Data (Stratified 80/20, seed=1992)
    print("\n--- Splitting Data (Train 80% / Test 20%, Stratified, Seed=1992) ---")
    X_train, X_test, y_train, y_test = train_test_split(
        df_clean['Message'],
        df_clean['Label'],
        test_size=0.2,
        stratify=df_clean['Label'],
        random_state=1992
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 3. Pipelines
    nb_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, token_pattern=r'[a-zA-Z]+')),
        ('model', MultinomialNB(alpha=1.0))
    ])

    svm_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(lowercase=True, token_pattern=r'[a-zA-Z]+')),
        ('model', LinearSVC(C=1.0, random_state=1992))
    ])

    # 4. Train & Evaluate
    models = [
        ("[Result 3] Naive Bayes Pipeline", nb_pipeline),
        ("[Result 4] Linear SVM Pipeline", svm_pipeline)
    ]

    for title, pipe in models:
        print("\n" + "=" * 60)
        print(f"Training & Evaluating: {title}")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label='spam')
        rec = recall_score(y_test, y_pred, pos_label='spam')
        f1 = f1_score(y_test, y_pred, pos_label='spam')
        cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])

        print(f"Accuracy   : {acc:.4%}")
        print(f"Precision  : {prec:.4%} (Positive: spam)")
        print(f"Recall     : {rec:.4%} (Positive: spam)")
        print(f"F-measure  : {f1:.4%} (Positive: spam)")
        print("Confusion Matrix:")
        print(f"                 Pred Ham    Pred Spam")
        print(f"  Actual Ham   : {cm[0][0]:<10}  {cm[0][1]:<10}")
        print(f"  Actual Spam  : {cm[1][0]:<10}  {cm[1][1]:<10}")

    # 5. Save best model
    model_output_dir = os.path.dirname(os.path.abspath(__file__))
    saved_model_path = os.path.join(model_output_dir, "svm_spam_pipeline.joblib")
    joblib.dump(svm_pipeline, saved_model_path)
    print("\n" + "=" * 60)
    print(f"Model saved to: {saved_model_path}")

    # 6. Inference Demo
    print("\n" + "=" * 60)
    print("[Demo] Inference with Raw Text:")
    samples = [
        "Hey friend, are we still meeting up for dinner tonight?",
        "URGENT! You have won £1,000 cash or a holiday! Call 09050000321 now to claim.",
        "Can you please send me the report when you are free?"
    ]
    preds = svm_pipeline.predict(samples)
    for text, pred in zip(samples, preds):
        print(f"[{pred.upper():<4}] -> {text}")
    print("=" * 60)


if __name__ == "__main__":
    main()
