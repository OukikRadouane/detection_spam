import joblib
import os
from typing import List

MODEL_FILE = 'model.joblib'
_model = None


def _ensure_model_loaded():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(f"Modèle '{MODEL_FILE}' introuvable. Lancez d'abord build_model.py.")
        _model = joblib.load(MODEL_FILE)
    return _model


def predict(texts: List[str]):
    model = _ensure_model_loaded()
    return model.predict(texts)


def predict_proba(texts: List[str]):
    model = _ensure_model_loaded()
    return model.predict_proba(texts)


def classify(message: str) -> dict:
    model = _ensure_model_loaded()
    pred = model.predict([message])[0]
    proba = model.predict_proba([message])[0]
    label = 'spam' if pred == 1 else 'non-spam'
    return {
        'label': label,
        'prob_spam': float(proba[1]),
        'prob_non_spam': float(proba[0])
    }

if __name__ == '__main__':
    # Petit test manuel
    try:
        result = classify("Win a free ticket now!!!")
        print(result)
    except FileNotFoundError as e:
        print(e)
