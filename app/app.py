"""
app/app.py
----------
Flask REST API that serves the trained model for real-time genre prediction.

Endpoints:
  GET  /health           → {"status": "ok"}
  POST /predict          → {"genre": "drama", "confidence": 0.87, "top5": [...]}
  POST /predict_batch    → [{"genre": ..., "confidence": ...}, ...]

Run:
    python app/app.py
    # or with Flask CLI:
    flask --app app/app.py run

Example curl:
    curl -X POST http://127.0.0.1:5000/predict \
         -H "Content-Type: application/json" \
         -d '{"title": "The Dark Knight", "description": "A masked vigilante fights crime in Gotham City."}'
"""

import os
import sys
import joblib
from flask import Flask, request, jsonify

# Allow sibling imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import clean_text
from feature_engineering import load_vectorizer

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

app = Flask(__name__)

# ── Load artefacts at startup ─────────────────────────────────────────────────
print("[app] Loading model artefacts …")
try:
    clf = joblib.load(os.path.join(MODEL_DIR, "genre_classifier.pkl"))
    vectorizer = load_vectorizer(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("[app] Artefacts loaded successfully.")
    READY = True
except Exception as e:
    print(f"[app] WARNING — Could not load artefacts: {e}")
    READY = False


def _predict_single(title: str, description: str) -> dict:
    """Core prediction logic for one movie."""
    combined = f"{title} {description}"
    cleaned = clean_text(combined)
    X = vectorizer.transform([cleaned])

    # Use predict_proba if available (LR), else predict (SVC)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[0]
        top_idx = probs.argsort()[::-1][:5]
        top5 = [
            {"genre": le.classes_[i], "confidence": round(float(probs[i]), 4)}
            for i in top_idx
        ]
        best_genre = top5[0]["genre"]
        confidence = top5[0]["confidence"]
    else:
        pred_idx = clf.predict(X)[0]
        best_genre = le.classes_[pred_idx]
        confidence = None
        top5 = [{"genre": best_genre, "confidence": confidence}]

    return {"genre": best_genre, "confidence": confidence, "top5": top5}


# ── Routes ───────────────────────────────────────────────────────────────────


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_ready": READY})


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        title = request.form.get("title", "")
        description = request.form.get("description", "")

        if not description:
            return "<h3>Description is required</h3><a href='/'>Go Back</a>"

        result = _predict_single(title, description)

        genre = result["genre"].title()
        confidence = round(result["confidence"] * 100, 2)

        top5_html = ""
        for i, g in enumerate(result["top5"], 1):
            top5_html += (
                f"<li>{g['genre'].title()} ({round(g['confidence']*100,2)}%)</li>"
            )

        return f"""
        <h1>🎬 Movie Genre Prediction</h1>
        <p><b>Title:</b> {title}</p>
        <p><b>Description:</b> {description}</p>

        <h2>🎯 Predicted Genre: {genre}</h2>
        <p><b>Confidence:</b> {confidence}%</p>

        <h3>Top Predictions:</h3>
        <ol>{top5_html}</ol>

        <br><a href="/">🔙 Try Another</a>
        """

    return """
    <h1>🎬 Movie Genre Classifier</h1>
    <form method="post">
        <input type="text" name="title" placeholder="Movie Title"><br><br>
        <textarea name="description" rows="5" cols="50" placeholder="Enter movie description..."></textarea><br><br>
        <input type="submit" value="Predict Genre">
    </form>
    """


@app.route("/predict", methods=["POST"])
def predict():
    if not READY:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    data = request.get_json(force=True)
    title = data.get("title", "")
    description = data.get("description", "")

    if not description:
        return jsonify({"error": "Field 'description' is required."}), 400

    result = _predict_single(title, description)
    return jsonify(result)


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    if not READY:
        return jsonify({"error": "Model not loaded. Run train.py first."}), 503

    data = request.get_json(force=True)
    movies = data if isinstance(data, list) else data.get("movies", [])

    if not movies:
        return (
            jsonify({"error": "Provide a JSON list of {title, description} objects."}),
            400,
        )

    results = [
        _predict_single(m.get("title", ""), m.get("description", "")) for m in movies
    ]
    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
