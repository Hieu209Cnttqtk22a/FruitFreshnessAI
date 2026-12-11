"""Load the trained artifacts once and run inference for all three models."""

import threading
import time

import joblib
import numpy as np
import onnxruntime as ort

from config import ConfigError, MODEL_DIR, load_model_config
from features import preprocess_mobilenet, rgb_histogram

MODEL_NAMES = ["MobileNetV2", "k-NN", "Linear SVM"]

_INPUT_CHANNELS = 3
_INPUT_SIZE = 224
_OUTPUT_CLASSES = 6
_HISTOGRAM_FEATURES = 96


class ModelLoadError(Exception):
    """Raised when a model file is missing, corrupt, or has an unexpected shape."""


_MODELS: dict | None = None
_MODEL_LOCK = threading.Lock()


def get_models() -> dict:
    global _MODELS
    if _MODELS is not None:
        return _MODELS

    with _MODEL_LOCK:
        if _MODELS is None:
            _MODELS = _build_bundle()
    return _MODELS


def _build_bundle() -> dict:
    cfg = load_model_config()
    bundle = {
        "config": cfg,
        "class_names": list(cfg["class_names"]),
        "onnx": None,
        "onnx_input": None,
        "knn": None,
        "svm": None,
        "errors": {},
    }

    try:
        bundle["onnx"], bundle["onnx_input"] = _load_onnx()
    except Exception as exc:
        bundle["errors"]["MobileNetV2"] = _message(exc)

    baselines = (
        ("k-NN", "knn", "baseline_knn.joblib"),
        ("Linear SVM", "svm", "baseline_linear_svm.joblib"),
    )
    for name, key, filename in baselines:
        try:
            bundle[key] = _load_pipeline(MODEL_DIR / filename, name)
        except Exception as exc:
            bundle["errors"][name] = _message(exc)

    return bundle


def model_status() -> dict:
    status = {"_config": {"ok": False, "error": None}}
    try:
        bundle = get_models()
    except ConfigError as exc:
        message = str(exc)
        status["_config"] = {"ok": False, "error": message}
        for name in MODEL_NAMES:
            status[name] = {"ok": False, "error": message}
        return status
    except Exception as exc:
        message = f"Could not load model configuration: {_message(exc)}"
        status["_config"] = {"ok": False, "error": message}
        for name in MODEL_NAMES:
            status[name] = {"ok": False, "error": message}
        return status

    status["_config"] = {"ok": True, "error": None}
    for name in MODEL_NAMES:
        error = bundle["errors"].get(name)
        status[name] = {"ok": error is None, "error": error}
    return status


def predict_one(image, model_name) -> dict:
    name = model_name if isinstance(model_name, str) else str(model_name)
    if image is None:
        return _error_result(name, "No image was provided for inference.")
    if name not in MODEL_NAMES:
        valid = ", ".join(MODEL_NAMES)
        return _error_result(name, f"Invalid model: {name}. Choose one of: {valid}.")

    try:
        bundle = get_models()
    except ConfigError as exc:
        return _error_result(name, str(exc))
    except Exception as exc:
        return _error_result(name, f"Could not load models: {_message(exc)}")

    load_error = bundle.get("errors", {}).get(name)
    if load_error:
        return _error_result(name, load_error)

    try:
        if name == "MobileNetV2":
            return _predict_mobilenet(image, bundle)
        return _predict_baseline(image, bundle, name)
    except (ValueError, ModelLoadError) as exc:
        return _error_result(name, str(exc))
    except Exception as exc:
        return _error_result(name, f"Inference error ({name}): {_message(exc)}")


def predict_all(image) -> list[dict]:
    results = []
    for name in MODEL_NAMES:
        try:
            results.append(predict_one(image, name))
        except Exception as exc:
            results.append(_error_result(name, f"Inference error ({name}): {_message(exc)}"))
    return results


def decode_scores(scores, labels=None) -> str:
    try:
        array = np.asarray(scores, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Model output is not a 6-class result: unreadable output ({exc}).") from exc
    if array.size != _OUTPUT_CLASSES:
        raise ValueError(
            f"Model output is not a 6-class result: expected 6 values, got {array.size}."
        )
    if not np.isfinite(array).all():
        raise ValueError("Model output is not a 6-class result: contains non-finite values (NaN/Inf).")
    class_names = list(labels) if labels is not None else load_model_config()["class_names"]
    if len(class_names) != _OUTPUT_CLASSES:
        raise ValueError(
            f"Model output is not a 6-class result: label list has {len(class_names)} entries."
        )
    return class_names[int(np.argmax(array))]


def _predict_mobilenet(image, bundle: dict) -> dict:
    labels = bundle["class_names"]
    started = time.perf_counter()
    tensor = preprocess_mobilenet(image, bundle["config"])
    expected_shape = (1, _INPUT_CHANNELS, _INPUT_SIZE, _INPUT_SIZE)
    if np.shape(tensor) != expected_shape:
        raise ValueError(
            f"MobileNetV2 tensor must have shape {expected_shape}; got {np.shape(tensor)}."
        )
    output = bundle["onnx"].run(None, {bundle["onnx_input"]: tensor})[0]
    scores = np.asarray(output, dtype=np.float64).ravel()
    label = decode_scores(scores, labels)
    index = int(np.argmax(scores))
    probabilities = _softmax(scores)
    probability = float(probabilities[index])
    latency_ms = _elapsed_ms(started)

    result = _base_result("MobileNetV2")
    _apply_label(result, label)
    result["score"] = probability
    result["score_type"] = "softmax"
    result["class_scores"] = [float(value) for value in probabilities]
    result["latency_ms"] = latency_ms
    return result


def _predict_baseline(image, bundle: dict, model_name: str) -> dict:
    labels = bundle["class_names"]
    pipeline = bundle["knn"] if model_name == "k-NN" else bundle["svm"]

    started = time.perf_counter()
    histogram = np.asarray(rgb_histogram(image), dtype=np.float32)
    if histogram.shape != (_HISTOGRAM_FEATURES,):
        raise ValueError(
            f"RGB histogram must have {_HISTOGRAM_FEATURES} values; got shape {histogram.shape}."
        )
    vector = histogram.reshape(1, -1)
    index = int(np.asarray(pipeline.predict(vector)).ravel()[0])
    if not 0 <= index < len(labels):
        raise ValueError(
            f"Model output is not a 6-class result: index {index} is outside {len(labels)} labels."
        )
    class_scores = None
    if model_name == "k-NN":
        shares = _knn_probabilities(pipeline, vector)
        if shares is not None and 0 <= index < len(shares):
            score = float(shares[index])
            score_type = "vote_fraction"
            class_scores = shares
        else:
            score = None
            score_type = None
    else:
        margins = _svm_scores(pipeline, vector)
        score, score_type = _svm_top_score(margins, index)
        if margins is not None and len(margins) == len(labels):
            class_scores = margins
    latency_ms = _elapsed_ms(started)

    result = _base_result(model_name)
    _apply_label(result, labels[index])
    result["score"] = score
    result["score_type"] = score_type
    result["class_scores"] = class_scores
    result["latency_ms"] = latency_ms
    return result


def _load_onnx() -> tuple:
    path = MODEL_DIR / "mobilenetv2.onnx"
    if not path.is_file():
        raise ModelLoadError(f"Missing ONNX artifact: {path}.")
    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ModelLoadError(f"Could not load ONNX {path.name}: {exc}") from exc

    inputs = session.get_inputs()
    if not inputs:
        raise ModelLoadError("ONNX model has no inputs.")
    shape = list(inputs[0].shape)
    if len(shape) != 4:
        raise ModelLoadError(f"ONNX input must be 4-D (batch, 3, 224, 224); got {shape}.")
    batch, channels, height, width = shape
    if isinstance(batch, int) and batch != 1:
        raise ModelLoadError(f"ONNX input must use batch = 1; got {batch}.")
    if channels != _INPUT_CHANNELS or height != _INPUT_SIZE or width != _INPUT_SIZE:
        raise ModelLoadError(
            f"ONNX input must be (1, 3, 224, 224); got {shape}."
        )

    outputs = session.get_outputs()
    if not outputs:
        raise ModelLoadError("ONNX model has no outputs.")
    out_shape = list(outputs[0].shape)
    if len(out_shape) != 2 or out_shape[-1] != _OUTPUT_CLASSES:
        raise ModelLoadError(f"ONNX output must have shape (batch, 6); got {out_shape}.")
    if isinstance(out_shape[0], int) and out_shape[0] != 1:
        raise ModelLoadError(f"ONNX output must use batch = 1; got {out_shape[0]}.")
    return session, inputs[0].name


def _load_pipeline(path, model_name: str):
    if not path.is_file():
        raise ModelLoadError(f"Missing model artifact {model_name}: {path}.")
    try:
        pipeline = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Could not load {model_name} from {path.name}: {exc}") from exc
    if not hasattr(pipeline, "predict"):
        raise ModelLoadError(f"{model_name} does not expose predict().")

    classes = getattr(pipeline, "classes_", None)
    if classes is None:
        raise ModelLoadError(f"Invalid {model_name} configuration: classes_ is missing.")
    values = np.asarray(classes).ravel()
    expected = np.arange(_OUTPUT_CLASSES)
    if (
        values.shape != (_OUTPUT_CLASSES,)
        or values.dtype.kind not in "iu"
        or not np.array_equal(values, expected)
    ):
        raise ModelLoadError(
            f"Invalid {model_name} configuration: classes_ must be [0, 1, 2, 3, 4, 5], "
            f"got {values.tolist()}."
        )

    features = getattr(pipeline, "n_features_in_", None)
    if features is not None and int(features) != _HISTOGRAM_FEATURES:
        raise ModelLoadError(
            f"Invalid {model_name} configuration: expected {_HISTOGRAM_FEATURES} features, "
            f"got {features}."
        )
    return pipeline


def _knn_probabilities(pipeline, vector) -> list | None:
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        probabilities = np.asarray(pipeline.predict_proba(vector), dtype=np.float64)
    except Exception:
        return None
    row = probabilities.ravel() if probabilities.ndim == 1 else probabilities[0]
    if row.size != _OUTPUT_CLASSES or not np.isfinite(row).all():
        return None
    return [float(value) for value in row]


def _svm_scores(pipeline, vector) -> list | None:
    if not hasattr(pipeline, "decision_function"):
        return None
    try:
        raw = np.asarray(pipeline.decision_function(vector), dtype=np.float64)
    except Exception:
        return None
    if raw.ndim == 2:
        values = raw[0]
    elif raw.ndim == 1:
        values = raw
    else:
        return None
    if not np.isfinite(values).all():
        return None
    return [float(value) for value in values]


def _svm_top_score(margins: list | None, index: int) -> tuple:
    if margins is None or not margins:
        return None, None
    if len(margins) == 1:
        margin = margins[0]
        if index == 1:
            return margin, "margin"
        if index == 0:
            return -margin, "margin"
        return None, None
    if not 0 <= index < len(margins):
        return None, None
    return margins[index], "margin"


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else np.zeros_like(exp)


def _base_result(model_name: str) -> dict:
    return {
        "model": model_name,
        "label": None,
        "fruit": None,
        "freshness": None,
        "score": None,
        "score_type": None,
        "class_scores": None,
        "latency_ms": None,
        "error": None,
    }


def _error_result(model_name: str, message: str) -> dict:
    result = _base_result(model_name)
    result["error"] = message
    return result


def _apply_label(result: dict, label: str) -> None:
    freshness_key, _, fruit_key = label.partition("_")
    result["label"] = label
    result["fruit"] = fruit_key.capitalize() or None
    result["freshness"] = freshness_key.capitalize() or None


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _message(exc: Exception) -> str:
    text = str(exc).strip()
    return text or exc.__class__.__name__
