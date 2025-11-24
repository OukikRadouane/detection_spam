from dotenv import load_dotenv
from flask import Flask, render_template_string, request
from model_service import classify
import os

load_dotenv()

password = os.getenv('PASSWORD')
print(password)

app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang='fr'>
<head>
  <meta charset='utf-8' />
  <title>Détection Spam</title>
  <style>
    body {font-family: Arial, sans-serif; margin: 2rem; background:#f7f9fc;}
    h1 {color:#333;}
    form {margin-bottom:1.5rem;}
    textarea {width:100%; height:140px; padding:0.5rem; font-size:1rem;}
    button {background:#2563eb; color:#fff; border:none; padding:0.6rem 1.2rem; cursor:pointer; border-radius:4px; font-size:1rem;}
    button:hover {background:#1d4ed8;}
    .result {padding:1rem; border-radius:6px; background:#fff; box-shadow:0 2px 6px rgba(0,0,0,0.1);}
    .spam {color:#b91c1c; font-weight:bold;}
    .non-spam {color:#047857; font-weight:bold;}
    .prob {font-size:0.9rem; color:#555;}
    footer {margin-top:2rem; font-size:0.8rem; color:#777;}
  </style>
</head>
<body>
  <h1>Détection de Spam</h1>
  <form method='POST'>
    <label for='message'>Message à analyser :</label><br>
    <textarea id='message' name='message' placeholder='Collez ici un SMS ou un email'></textarea><br><br>
    <button type='submit'>Classifier</button>
  </form>
  {% if result %}
  <div class='result'>
    <div>Résultat: <span class='{{ 'spam' if result.label == 'spam' else 'non-spam' }}'>{{ result.label.upper() }}</span></div>
    <div class='prob'>Probabilité Spam: {{ '%.2f' % result.prob_spam }} | Probabilité Non-Spam: {{ '%.2f' % result.prob_non_spam }}</div>
  </div>
  {% endif %}
  <footer>Modèle LogisticRegression + TF-IDF (scikit-learn)</footer>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    if request.method == 'POST':
        message = request.form.get('message', '').strip()
        if message:
            r = classify(message)
            # convertir dict en objet simple pour le template
            class Obj:  # noqa: D401
                def __init__(self, d):
                    self.label = d['label']
                    self.prob_spam = d['prob_spam']
                    self.prob_non_spam = d['prob_non_spam']
            result = Obj(r)
    return render_template_string(PAGE, result=result)

if __name__ == '__main__':
    # Lancer: python app.py (après entrainement du modèle)
    app.run(host='0.0.0.0', port=5000, debug=True)
