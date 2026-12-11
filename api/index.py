"""ASL fingerspelling inference API."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024

ROOT = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT / "model_weights.npz"
FEATURE_COUNT = 273
LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
PAIRWISE = np.triu_indices(21, 1)

feature_mean = None
feature_scale = None
letter_classes = LETTERS.copy()
network_layers = []
model_error = "Model file is missing. Train and export the model first."


def load_model():
    global feature_mean, feature_scale, letter_classes, network_layers, model_error
    if not WEIGHTS_PATH.is_file():
        return
    try:
        with np.load(WEIGHTS_PATH, allow_pickle=False) as data:
            mean = np.asarray(data["mean"], dtype=np.float32)
            scale = np.asarray(data["scale"], dtype=np.float32)
            classes = [str(x) for x in data["classes"].tolist()]
            layers = []
            i = 0
            previous = FEATURE_COUNT
            while f"w{i}" in data.files and f"b{i}" in data.files:
                weights = np.asarray(data[f"w{i}"], dtype=np.float32)
                biases = np.asarray(data[f"b{i}"], dtype=np.float32)
                if weights.ndim != 2 or weights.shape[0] != previous or biases.shape != (weights.shape[1],):
                    raise ValueError(f"Invalid dimensions in layer {i}.")
                if not np.isfinite(weights).all() or not np.isfinite(biases).all():
                    raise ValueError(f"Non-finite values in layer {i}.")
                layers.append((weights, biases))
                previous = weights.shape[1]
                i += 1
            if mean.shape != (FEATURE_COUNT,) or scale.shape != (FEATURE_COUNT,):
                raise ValueError("Feature scaler must contain 273 values.")
            if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("Feature scaler contains invalid values.")
            if not classes or len(set(classes)) != len(classes) or previous != len(classes) or not layers:
                raise ValueError("Model output layer does not match its classes.")
            if any(label not in LETTERS for label in classes):
                raise ValueError("Model contains unsupported class labels.")
        feature_mean, feature_scale = mean, scale
        letter_classes, network_layers = classes, layers
        model_error = None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        network_layers = []
        feature_mean = feature_scale = None
        model_error = f"Could not load model: {exc}"
        app.logger.exception("Model loading failed")


def extract_features(points):
    centered = points - points[0]
    scale = max(float(np.linalg.norm(centered, axis=1).mean()), 1e-6)
    normalized = centered / scale
    distances = np.linalg.norm(normalized[:, None, :] - normalized[None, :, :], axis=-1)
    return np.concatenate((normalized.reshape(-1), distances[PAIRWISE])).astype(np.float32)


def predict(points):
    features = (extract_features(points) - feature_mean) / feature_scale
    values = features
    for i, (weights, biases) in enumerate(network_layers):
        values = values @ weights + biases
        if i < len(network_layers) - 1:
            values = np.maximum(values, 0)
    values = values - np.max(values)
    exp = np.exp(np.clip(values, -80, 80))
    return exp / exp.sum()


load_model()


@app.get("/api/health")
@app.get("/api/index/health")
@app.get("/api/index")
def health():
    ready = bool(network_layers)
    return jsonify(ok=ready, model_loaded=ready, letters=len(letter_classes), error=model_error), (200 if ready else 503)


@app.post("/api/predict")
@app.post("/api/index/predict")
def predict_view():
    if not network_layers:
        return jsonify(error=model_error or "Recognition model is unavailable."), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Expected a JSON object."), 400
    try:
        points = np.asarray(payload["pts"], dtype=np.float32)
        width, height = float(payload.get("w", 1)), float(payload.get("h", 1))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send pts as a 21x3 array and positive w/h values."), 400
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return jsonify(error="pts must contain 21 finite 3D points."), 400
    if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
        return jsonify(error="w and h must be positive finite numbers."), 400
    try:
        probabilities = predict(points * np.array([width, height, width], dtype=np.float32))
    except (ValueError, FloatingPointError, RuntimeError) as exc:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Please try again."), 500
    return jsonify(classes=letter_classes, probs=[round(float(x), 6) for x in probabilities])


@app.post("/api/clean")
@app.post("/api/index/clean")
def clean_text():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("text", ""), str):
        return jsonify(error="text must be a string."), 400
    text = payload.get("text", "")
    if len(text) > 2000:
        return jsonify(error="Text exceeds the 2000 character limit."), 400
    cleaned = " ".join(text.split())
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
        if cleaned[-1] not in ".!?":
            cleaned += "."
    return jsonify(cleaned=cleaned)


@app.route("/api/index.py", methods=["GET", "POST"])
def vercel_dispatch():
    # vercel.json forwards /api/<endpoint> here with ?route=<endpoint>.
    endpoint = request.args.get("route", "health").strip("/")
    if endpoint == "health" and request.method == "GET":
        return health()
    if endpoint == "predict" and request.method == "POST":
        return predict_view()
    if endpoint == "clean" and request.method == "POST":
        return clean_text()
    return jsonify(error="Unknown API endpoint or HTTP method."), 404


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="Request body is too large."), 413


if __name__ == "__main__":
    from flask import send_from_directory
    public_dir = ROOT.parent / "public"

    @app.get("/")
    def home():
        return send_from_directory(public_dir, "index.html")

    @app.get("/<path:filename>")
    def assets(filename):
        return send_from_directory(public_dir, filename)

    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
