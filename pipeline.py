"""
pipeline.py - Blocks 02 to 06 joined together: photo -> decision.

Used by both app.py (live) and evaluate scripts.
"""
import os

import joblib
import numpy as np

from calibrate import calibrate, load_rgb, CalibrationError
from features import extract_features

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model.joblib")


def load_bundle(path=MODEL_PATH):
    """The saved model bundle: classifier + negative colour + threshold."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def analyze(image, bundle):
    """
    image:  file path or raw bytes
    bundle: dict from train.py
    Returns dict(result, confidence, p_positive, checks, problems, card_corrected)
    """
    try:
        cal = calibrate(load_rgb(image))
    except CalibrationError as e:
        return {"result": "Inconclusive", "confidence": None, "p_positive": None,
                "checks": {}, "problems": [str(e)], "card_corrected": None}

    feats = extract_features(cal["pad"], bundle["negative_lab"])
    proba = bundle["model"].predict_proba(feats.reshape(1, -1))[0]
    classes = list(bundle["model"].classes_)
    p_pos = float(proba[classes.index(1)])
    confidence = max(p_pos, 1 - p_pos)
    label = "Positive" if p_pos >= 0.5 else "Negative"

    problems = list(cal["problems"])
    # ---- Block 06: the confidence gate --------------------------------------
    if problems:
        result = "Inconclusive"
    elif confidence < bundle["tau"]:
        result = "Inconclusive"
        problems.append("model confidence %.2f is below threshold %.2f" % (confidence, bundle["tau"]))
    else:
        result = label

    return {
        "result": result,
        "model_label": label,
        "confidence": round(confidence, 3),
        "p_positive": round(p_pos, 3),
        "checks": cal["checks"],
        "problems": problems,
        "features": dict(zip(bundle["feature_names"], np.round(feats, 3).tolist())),
        "card_corrected": cal["card_corrected"],
    }
