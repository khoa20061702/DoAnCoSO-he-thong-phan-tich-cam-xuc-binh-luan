"""Nạp mô hình đã huấn luyện và dự đoán cảm xúc."""
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .preprocess import clean_text

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.joblib"


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Chưa có mô hình. Hãy chạy: python -m src.train")
    return joblib.load(MODEL_PATH)


def predict_one(text: str) -> str:
    return str(load_model().predict([clean_text(text)])[0])


def predict_df(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    out = df.copy()
    out["sentiment"] = load_model().predict(out[text_col].map(clean_text))
    return out
