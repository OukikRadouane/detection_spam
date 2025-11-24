import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

DATA_FILE = 'spam.csv'
MODEL_FILE = 'model.joblib'


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Expect columns: Category, Message
    if 'Category' not in df.columns or 'Message' not in df.columns:
        raise ValueError('Le fichier CSV doit contenir les colonnes Category et Message.')
    return df


def train(df: pd.DataFrame):
    X = df['Message']
    y = df['Category'].map({'ham': 0, 'spam': 1})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english')),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, MODEL_FILE)
    print(f'Modèle sauvegardé dans {MODEL_FILE}')


if __name__ == '__main__':
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f'Fichier {DATA_FILE} introuvable.')
    data = load_data(DATA_FILE)
    train(data)
