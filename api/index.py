import os
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)

current_directory = os.path.dirname(os.path.abspath(__file__))
weights_file_path = os.path.join(current_directory, "model_weights.npz")

upper_triangle_indices = np.triu_indices(21, 1)
default_letters = list("ABCDEFGHIKLMNOPQRSTUVWXY")
feature_mean = None
feature_scale = None
letter_classes = default_letters
network_layers = []

if os.path.exists(weights_file_path):
    loaded_weights = np.load(weights_file_path)
    feature_mean = loaded_weights["mean"]
    feature_scale = loaded_weights["scale"]
    letter_classes = [str(label) for label in loaded_weights["classes"]]
    layer_index = 0
    while f"w{layer_index}" in loaded_weights.files:
        network_layers.append((loaded_weights[f"w{layer_index}"], loaded_weights[f"b{layer_index}"]))
        layer_index += 1


@app.before_request
def normalize_vercel_api_path():
    if request.path.startswith("/api/index/"):
        request.environ["PATH_INFO"] = "/api/" + request.path[len("/api/index/"):]
    elif request.path == "/api/index":
        request.environ["PATH_INFO"] = "/api/health"


def extract_features(hand_points):
    centered_points = hand_points - hand_points[0]
    average_scale = max(float(np.linalg.norm(centered_points, axis=1).mean()), 1e-6)
    normalized_points = centered_points / average_scale
    pairwise_distances = np.linalg.norm(normalized_points[:, None, :] - normalized_points[None, :, :], axis=-1)
    return np.concatenate([normalized_points.flatten(), pairwise_distances[upper_triangle_indices]]).astype(np.float32)


def compute_probabilities(hand_points):
    if not network_layers or feature_mean is None or feature_scale is None:
        fallback_scores = np.zeros(len(letter_classes), dtype=np.float32)
        fallback_scores[0] = 1.0
        return fallback_scores

    scaled_features = (extract_features(hand_points) - feature_mean) / feature_scale
    activations = scaled_features
    for layer_number, (weight_matrix, bias_vector) in enumerate(network_layers):
        activations = activations @ weight_matrix + bias_vector
        if layer_number < len(network_layers) - 1:
            activations = np.maximum(activations, 0)
    shifted_logits = activations - activations.max()
    exponential_values = np.exp(shifted_logits)
    return exponential_values / exponential_values.sum()


@app.route("/api/health")
def health_view():
    return jsonify(ok=True, letters=len(letter_classes), model_loaded=bool(network_layers))


@app.route("/api/predict", methods=["POST"])
def predict_view():
    payload = request.get_json(silent=True) or {}
    try:
        hand_points = np.array(payload["pts"], dtype=np.float32)
        frame_width = float(payload["w"])
        frame_height = float(payload["h"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="send pts, w and h"), 400

    if hand_points.shape != (21, 3) or not np.isfinite(hand_points).all() or frame_width <= 0 or frame_height <= 0:
        return jsonify(error="pts has to be 21x3 numbers"), 400

    scaled_points = hand_points * np.array([frame_width, frame_height, frame_width], dtype=np.float32)
    probabilities = compute_probabilities(scaled_points)
    return jsonify(classes=letter_classes, probs=[round(float(prob), 4) for prob in probabilities])


@app.route("/api/clean", methods=["POST"])
def clean_text_view():
    payload = request.get_json(silent=True) or {}
    raw_text = str(payload.get("text", ""))
    words = raw_text.strip().split()
    if not words:
        return jsonify(cleaned="")
    cleaned_sentence = " ".join(words).capitalize()
    if cleaned_sentence[-1] not in ".!?":
        cleaned_sentence += "."
    return jsonify(cleaned=cleaned_sentence)


if __name__ == "__main__":
    from flask import send_from_directory
    public_folder = os.path.join(current_directory, "..", "public")

    @app.route("/")
    def home_view():
        return send_from_directory(public_folder, "index.html")

    @app.route("/<path:filename>")
    def public_files_view(filename):
        return send_from_directory(public_folder, filename)

    app.run(port=5000, debug=True)
