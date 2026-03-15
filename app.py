"""
app.py — CropSense Flask Web Application
=========================================
Routes:
  GET  /                 → Main dashboard
  POST /upload           → Upload & train on new CSV
  POST /predict          → Predict yield from form inputs
  GET  /api/metadata     → Return model metadata as JSON
  GET  /api/crop-stats   → Per-crop statistics
"""

import os
import json
import traceback
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

import joblib

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
DATA_DIR    = os.path.join(BASE_DIR, "data")
UPLOAD_DIR  = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

# ── Load models at startup ────────────────────────────────────────
_models = {}
_meta   = {}

def load_models():
    global _models, _meta
    try:
        _models = {
            "rf":  joblib.load(os.path.join(MODELS_DIR, "rf_model.pkl")),
            "gb":  joblib.load(os.path.join(MODELS_DIR, "gb_model.pkl")),
            "lr":  joblib.load(os.path.join(MODELS_DIR, "lr_model.pkl")),
            "le":  joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl")),
        }
        with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
            _meta = json.load(f)
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"⚠️  Could not load models: {e}")
        print("   Run: python train.py  to generate models first")

load_models()


# ── ROUTES ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", meta=_meta)


@app.route("/upload", methods=["POST"])
def upload():
    """Accept a CSV, retrain models, return new metadata."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported"}), 400

    filename = secure_filename(f.filename)
    path     = os.path.join(UPLOAD_DIR, filename)
    f.save(path)

    try:
        from train import train
        meta = train(path)
        load_models()  # reload after retraining
        return jsonify({"success": True, "meta": meta})
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/predict", methods=["POST"])
def predict():
    """Run inference with all 3 models and return results."""
    if not _models:
        return jsonify({"error": "Models not loaded. Run train.py first."}), 503

    data = request.get_json()
    try:
        crop = data["crop"].strip().lower()
        le   = _models["le"]

        if crop not in le.classes_:
            return jsonify({"error": f"Unknown crop: {crop}. Known: {le.classes_.tolist()}"}), 400

        crop_enc = int(le.transform([crop])[0])
        features = [
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
            crop_enc,
        ]
        import pandas as pd
        X = pd.DataFrame([features], columns=_meta["features"])

        rf_pred = float(_models["rf"].predict(X)[0])
        gb_pred = float(_models["gb"].predict(X)[0])
        lr_pred = float(_models["lr"].predict(X)[0])

        # Confidence: based on RF tree variance (std of tree predictions)
        tree_preds = np.array([t.predict(X)[0] for t in _models["rf"].estimators_])
        pred_std   = float(tree_preds.std())
        confidence = max(60, min(98, round(100 - (pred_std / max(rf_pred, 0.1)) * 80)))

        # Supply chain advisory
        crop_st = _meta.get("crop_stats", {}).get(crop, {})
        avg_yield = crop_st.get("mean", rf_pred)
        gap_pct   = round((rf_pred - avg_yield) / max(avg_yield, 0.01) * 100, 1)

        if rf_pred >= avg_yield * 1.1:
            advisory = "above_average"
        elif rf_pred <= avg_yield * 0.85:
            advisory = "below_average"
        else:
            advisory = "on_track"

        return jsonify({
            "rf":         round(rf_pred, 3),
            "gb":         round(gb_pred, 3),
            "lr":         round(lr_pred, 3),
            "confidence": confidence,
            "pred_std":   round(pred_std, 3),
            "avg_yield":  round(avg_yield, 3),
            "gap_pct":    gap_pct,
            "advisory":   advisory,
            "crop":       crop,
        })

    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/metadata")
def api_metadata():
    return jsonify(_meta)


@app.route("/api/crop-stats")
def api_crop_stats():
    return jsonify(_meta.get("crop_stats", {}))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
