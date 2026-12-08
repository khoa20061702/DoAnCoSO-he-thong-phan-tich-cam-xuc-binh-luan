"""Huấn luyện và so sánh các mô hình phân loại cảm xúc.

Chạy: python -m src.train [--data data/sample_comments.csv]
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "naive_bayes": MultinomialNB(),
    "logistic_regression": LogisticRegression(max_iter=1000),
    "linear_svm": LinearSVC(),
}


def main(data_path: str) -> None:
    df = pd.read_csv(data_path).dropna(subset=["text", "label"])
    df["clean"] = df["text"].map(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    results = {}
    best_name, best_f1, best_pipe = None, -1.0, None
    for name, clf in MODELS.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2))), ("clf", clf)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        f1 = f1_score(y_test, pred, average="macro")
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1,
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        print(f"{name}: acc={results[name]['accuracy']:.3f} f1={f1:.3f}")
        if f1 > best_f1:
            best_name, best_f1, best_pipe = name, f1, pipe

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump(best_pipe, ROOT / "models" / "best_model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(
        json.dumps({"best": best_name, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Mô hình tốt nhất: {best_name} (F1={best_f1:.3f}) -> models/best_model.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sample_comments.csv"))
    main(ap.parse_args().data)
