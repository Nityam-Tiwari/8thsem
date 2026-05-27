import os
import io
import hashlib

from flask import Flask, jsonify, request
from flask_cors import CORS

import numpy as np
import cv2
from PIL import Image, UnidentifiedImageError


app = Flask(__name__)
CORS(app)


# Path to the pretrained Keras model (place your real model here)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "deepfake_model.h5")

# Cache the model so we load it only once
_MODEL = None

# If your model outputs probabilities in a different order than expected,
# you can adjust without changing code:
# - FAKE_PROB_MODE:
#     "fake" => output is p(fake)
#     "real" => output is p(real) and we invert it
# - FAKE_INDEX:
#     when output shape is (1,2), choose which index is p(fake)
FAKE_PROB_MODE = os.getenv("FAKE_PROB_MODE", "fake").strip().lower()
FAKE_INDEX = int(os.getenv("FAKE_INDEX", "1"))
MOCK_FAKE_THRESHOLD = float(os.getenv("MOCK_FAKE_THRESHOLD", "0.6"))


def _allowed_image(file_storage) -> bool:
    """Basic validation for uploaded files."""
    if not file_storage:
        return False

    filename = (file_storage.filename or "").strip()
    if not filename:
        return False

    # Trust mimetype first, fallback to filename extension
    mimetype = (file_storage.mimetype or "").lower()
    if mimetype.startswith("image/"):
        return True

    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ext = os.path.splitext(filename)[1].lower()
    return ext in allowed_ext


def _load_keras_model():
    """Load model if available. If missing, return None (mock mode)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not os.path.exists(MODEL_PATH):
        _MODEL = None
        return _MODEL

    # If this is the placeholder file (too small to be a real .h5), skip loading.
    # This keeps the MVP runnable without a trained model present.
    try:
        if os.path.getsize(MODEL_PATH) < 1024:
            _MODEL = None
            return _MODEL
    except OSError:
        _MODEL = None
        return _MODEL

    # Import TensorFlow lazily so mock mode doesn't require it.
    from tensorflow.keras.models import load_model

    try:
        _MODEL = load_model(MODEL_PATH)
    except Exception:
        # If the file exists but can't be loaded, fall back to mock mode
        _MODEL = None
    return _MODEL


def _get_model_input_format(model):
    """
    Returns: (height, width, channels, channels_first)
    Supports common shapes:
      - (None, H, W, C) channels-last
      - (None, C, H, W) channels-first
    """
    input_shape = getattr(model, "input_shape", None)
    if not input_shape or len(input_shape) != 4:
        # Safe default for beginner projects
        return 224, 224, 3, False

    # channels-last
    _, d1, d2, d3 = input_shape
    if d3 in (1, 3):
        return int(d1), int(d2), int(d3), False

    # channels-first
    if d1 in (1, 3):
        # input_shape: (None, C, H, W)
        return int(d2), int(d3), int(d1), True

    # Fallback
    return 224, 224, 3, False


def _preprocess_image(image_bytes: bytes, model):
    """
    Preprocess using Pillow + OpenCV:
    - Validate/convert image with PIL
    - Resize with OpenCV to the model input size
    - Normalize to [0, 1]
    - Return a numpy array ready for model.predict
    """
    channels_first = False
    height, width, channels = 224, 224, 3

    if model is not None:
        height, width, channels, channels_first = _get_model_input_format(model)

    # Pillow validates and converts
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_np = np.array(img)  # RGB, shape: (H, W, 3)

    # Convert to grayscale if needed
    if channels == 1:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)  # (H, W)
        img_np = np.expand_dims(img_np, axis=-1)  # (H, W, 1)

    # Resize with OpenCV
    img_resized = cv2.resize(img_np, (width, height), interpolation=cv2.INTER_AREA)

    # Normalize
    img_resized = img_resized.astype("float32") / 255.0

    # Channels-first if the model expects it
    if channels_first:
        img_resized = np.transpose(img_resized, (2, 0, 1))  # (C, H, W)

    # Add batch dimension
    img_batch = np.expand_dims(img_resized, axis=0)
    return img_batch


def _mock_prediction_from_batch(img_batch: np.ndarray):
    """
    Lightweight "demo mode" classifier using image heuristics.

    This is NOT a real deepfake detector, but it avoids the previous
    deterministic mock that could label real photos as fake.

    Heuristic idea:
    - Deepfakes often look smoother/less textured.
    - We estimate texture using edge density + Laplacian variance.
    """
    # Expect channels-last for our mock path (default: (1, H, W, 3))
    img = img_batch[0]
    if img.ndim == 3 and img.shape[0] in (1, 3):
        # channels-first -> convert to channels-last
        img = np.transpose(img, (1, 2, 0))

    # Convert normalized float image [0,1] to uint8 [0,255]
    img_uint8 = (np.clip(img, 0, 1) * 255).astype("uint8")
    if img_uint8.shape[-1] == 1:
        gray = img_uint8[:, :, 0]
    else:
        gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)

    # Texture signals
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())  # higher => more texture/sharpness
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = float(np.count_nonzero(edges)) / float(edges.size)  # higher => more edges

    # Normalize into [0,1] ranges with conservative defaults.
    # (These are heuristic constants chosen so typical phone photos end up "Real".)
    lap_norm = (lap_var - 40.0) / 400.0
    lap_norm = float(np.clip(lap_norm, 0.0, 1.0))

    edge_norm = (edge_ratio - 0.005) / 0.07
    edge_norm = float(np.clip(edge_norm, 0.0, 1.0))

    # "Texture score" => higher means more likely REAL.
    texture_score = 0.6 * lap_norm + 0.4 * edge_norm
    p_fake = float(1.0 - texture_score)
    p_fake = float(np.clip(p_fake, 0.01, 0.99))

    label = "Fake" if p_fake >= MOCK_FAKE_THRESHOLD else "Real"
    conf = p_fake if label == "Fake" else 1.0 - p_fake
    return label, f"{conf * 100:.0f}%", p_fake


def _predict_with_model_batch(model, img_batch: np.ndarray):
    """Run Keras model inference and format output (expects preprocessed batch)."""
    preds = model.predict(img_batch, verbose=0)

    # Common cases:
    # - scalar / single probability: shape (1, 1) or (1,)
    # - 2-class softmax: shape (1, 2) => [Real, Fake]
    preds = np.array(preds)

    if preds.ndim >= 2 and preds.shape[1] == 1:
        p = float(preds[0][0])
        # Some models output p(fake), others output p(real)
        p_fake = p if FAKE_PROB_MODE == "fake" else (1.0 - p)
    elif preds.ndim >= 2 and preds.shape[1] == 2:
        # Use configured index so you can match your model’s class order.
        p_fake = float(preds[0][FAKE_INDEX])
    else:
        # Fallback: take the max probability and map to Fake if index 1
        flat = preds.reshape(preds.shape[0], -1)
        idx = int(np.argmax(flat[0]))
        if flat.shape[1] > 1:
            p_fake = float(flat[0][1]) if idx == 1 else float(1.0 - flat[0][1])
        else:
            p_fake = float(flat[0][0])

    label = "Fake" if p_fake >= 0.5 else "Real"
    conf = p_fake if label == "Fake" else 1.0 - p_fake
    return label, f"{conf * 100:.0f}%"


@app.route("/predict", methods=["POST"])
def predict():
    # Validate upload
    if "image" not in request.files:
        return jsonify({"error": "No image file found. Use form field name 'image'."}), 400

    file = request.files["image"]
    if not _allowed_image(file):
        return jsonify({"error": "Invalid upload. Please upload a valid image file."}), 400

    try:
        image_bytes = file.read()
        if not image_bytes:
            return jsonify({"error": "Empty file uploaded."}), 400

        model = _load_keras_model()
        # Always preprocess first (even in mock mode) so invalid uploads fail cleanly.
        try:
            img_batch = _preprocess_image(image_bytes, model)
        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({"error": "Invalid image file."}), 400

        if model is None:
            prediction, confidence, _ = _mock_prediction_from_batch(img_batch)
            return jsonify({"prediction": prediction, "confidence": confidence, "mode": "mock"})
        else:
            prediction, confidence = _predict_with_model_batch(model, img_batch)
            return jsonify({"prediction": prediction, "confidence": confidence, "mode": "model"})
    except Exception as e:
        # Beginner-friendly error message, but don't leak stack traces
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


if __name__ == "__main__":
    # Run on all interfaces so the React frontend can reach it.
    app.run(host="0.0.0.0", port=5000, debug=True)
