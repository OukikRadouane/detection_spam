# Projet Détection de Spam (SMS)

Ce projet entraîne un modèle de classification (Logistic Regression + TF-IDF) pour détecter si un message est "spam" ou "ham" à partir du fichier `spam.csv`.

## Structure

- `spam.csv` : Dataset (colonnes `Category`, `Message`).
- `build_model.py` : Script d'entraînement et sauvegarde du modèle (`model.joblib`).
- `model_service.py` : Chargement du modèle + fonctions de prédiction.
- `app.py` : Interface web Flask simple pour tester des messages.
- `requirements.txt` : Dépendances Python.

## Installation

```powershell
# Créer un environnement virtuel (optionnel mais recommandé)
python -m venv .venv

# Activer l'environnement (PowerShell)
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
pip install -r requirements.txt
```

## Entraîner le modèle

```powershell
python build_model.py
```
Vous verrez l'accuracy et un rapport de classification, puis un fichier `model.joblib` sera créé.

## Lancer l'interface web

Assurez-vous que `model.joblib` est présent (après l'entraînement) :

```powershell
python app.py
```
Puis ouvrir dans votre navigateur: http://127.0.0.1:5000

## Exemple d'utilisation API (facultatif)

Vous pouvez adapter `app.py` pour ajouter une route JSON :
```python
from flask import jsonify
@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(force=True)
    msg = data.get('message', '')
    return jsonify(classify(msg))
```

## Améliorations possibles
- Gestion multilingue et normalisation avancée (emoji, accents).
- Ajout de modèles plus avancés (SVM, Naive Bayes, Transformers).
- Sauvegarde des métriques dans un fichier.
- Ajout de tests unitaires.

## Licence
Usage éducatif.
