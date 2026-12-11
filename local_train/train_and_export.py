import os
import urllib.request
from collections import Counter

import cv2
import joblib
import mediapipe as mp
import numpy as np
from datasets import load_dataset
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

current_folder = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_folder)
hand_model_path = os.path.join(current_folder, "hand_landmarker.task")
base_dataset_path = os.path.join(current_folder, "asl_static_letters_data.npz")
trained_model_path = os.path.join(current_folder, "asl_model.joblib")
exported_weights_path = os.path.join(project_root, "api", "model_weights.npz")

hand_model_url = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
dataset_name = "Marxulia/asl_sign_languages_alphabets_v03"
augmented_copies = 5
upper_triangle_indices = np.triu_indices(21, 1)


def create_landmarker():
    if not os.path.exists(hand_model_path):
        urllib.request.urlretrieve(hand_model_url, hand_model_path)
    with open(hand_model_path, "rb") as model_file:
        model_bytes = model_file.read()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_points(landmarks, width, height):
    return np.array([[pt.x * width, pt.y * height, pt.z * width] for pt in landmarks], dtype=np.float32)


def extract_features(hand_points):
    centered_points = hand_points - hand_points[0]
    average_scale = max(float(np.linalg.norm(centered_points, axis=1).mean()), 1e-6)
    normalized_points = centered_points / average_scale
    pairwise_distances = np.linalg.norm(normalized_points[:, None, :] - normalized_points[None, :, :], axis=-1)
    return np.concatenate([normalized_points.flatten(), pairwise_distances[upper_triangle_indices]]).astype(np.float32)


def augment_points(hand_points, random_generator):
    centered_points = hand_points - hand_points[0]
    average_scale = max(float(np.linalg.norm(centered_points, axis=1).mean()), 1e-6)
    if random_generator.random() < 0.5:
        centered_points[:, 0] *= -1
    angle_z = np.deg2rad(random_generator.uniform(-20, 20))
    cos_z, sin_z = np.cos(angle_z), np.sin(angle_z)
    centered_points = centered_points @ np.array([[cos_z, -sin_z, 0], [sin_z, cos_z, 0], [0, 0, 1]], dtype=np.float32).T
    angle_y = np.deg2rad(random_generator.uniform(-20, 20))
    cos_y, sin_y = np.cos(angle_y), np.sin(angle_y)
    centered_points = centered_points @ np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]], dtype=np.float32).T
    centered_points = centered_points * random_generator.uniform(0.9, 1.1, size=3).astype(np.float32)
    centered_points = centered_points + random_generator.normal(0, 0.012 * average_scale, centered_points.shape).astype(np.float32)
    return centered_points


def build_dataset():
    if os.path.exists(base_dataset_path):
        return
    dataset = load_dataset(dataset_name, split="train")
    image_column = None
    label_column = None
    for col_name, feature_info in dataset.features.items():
        if feature_info.__class__.__name__ == "Image":
            image_column = col_name
        if feature_info.__class__.__name__ == "ClassLabel":
            label_column = col_name

    label_names = dataset.features[label_column].names
    landmarker = create_landmarker()
    collected_points = []
    collected_labels = []

    if image_column is None or label_column is None:
        raise RuntimeError("Dataset must contain an Image column and a ClassLabel column.")

    for row in dataset:
        label = str(label_names[row[label_column]]).strip().upper()
        # J and Z are movement-based ASL letters, not static handshapes.
        if label in {"J", "Z"}:
            continue
        rgb_image = np.array(row[image_column].convert("RGB"))
        padding = int(0.25 * max(rgb_image.shape[:2]))
        padded_image = cv2.copyMakeBorder(rgb_image, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
        detection = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(padded_image)))
        if detection.hand_landmarks:
            height, width = padded_image.shape[:2]
            collected_points.append(landmarks_to_points(detection.hand_landmarks[0], width, height))
            collected_labels.append(label)

    landmarker.close()
    if not collected_points:
        raise RuntimeError("No hands were detected in the training dataset.")
    found_labels = set(collected_labels)
    expected_labels = set("ABCDEFGHIKLMNOPQRSTUVWXY")
    if found_labels != expected_labels:
        missing = sorted(expected_labels - found_labels)
        raise RuntimeError(f"Dataset is missing static letter classes: {missing}")
    np.savez_compressed(base_dataset_path, pts=np.array(collected_points), labels=np.array(collected_labels))
    print(f"Saved {len(collected_points)} hand samples across {len(found_labels)} static letters.")


def train_and_export():
    dataset_archive = np.load(base_dataset_path)
    all_points = list(dataset_archive["pts"])
    all_labels = [str(label) for label in dataset_archive["labels"]]

    random_generator = np.random.default_rng(0)
    train_pts, test_pts, train_labels, test_labels = train_test_split(
        all_points, all_labels, test_size=0.15, stratify=all_labels, random_state=0
    )

    feature_rows = [extract_features(pts) for pts in train_pts]
    target_labels = list(train_labels)
    for _ in range(augmented_copies):
        for pts, label in zip(train_pts, train_labels):
            feature_rows.append(extract_features(augment_points(pts, random_generator)))
            target_labels.append(label)

    pipeline = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1e-3,
            batch_size=256,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=0,
        ),
    )
    pipeline.fit(np.array(feature_rows), np.array(target_labels))

    test_features = np.array([extract_features(pts) for pts in test_pts])
    predictions = pipeline.predict(test_features)
    accuracy = (predictions == np.array(test_labels)).mean()
    print(f"Validation accuracy: {accuracy:.1%}")
    print("Model classes:", ", ".join(str(label) for label in pipeline.classes_))

    joblib.dump(pipeline, trained_model_path)

    scaler = pipeline.steps[0][1]
    classifier = pipeline.steps[-1][1]
    exported_arrays = {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "classes": np.array([str(label) for label in classifier.classes_]),
    }
    for layer_idx, (weights, biases) in enumerate(zip(classifier.coefs_, classifier.intercepts_)):
        exported_arrays[f"w{layer_idx}"] = weights.astype(np.float32)
        exported_arrays[f"b{layer_idx}"] = biases.astype(np.float32)

    os.makedirs(os.path.dirname(exported_weights_path), exist_ok=True)
    np.savez_compressed(exported_weights_path, **exported_arrays)


if __name__ == "__main__":
    build_dataset()
    train_and_export()
