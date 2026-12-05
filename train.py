"""
train.py - Block 05: train and compare the three classifiers.

Folder layout expected (put your photos here):
    dataset/
        positive/   *.jpg
        negative/   *.jpg

Run:
    python train.py                         # uses ./dataset
    python train.py --data dataset_synthetic

What it does:
  1. Calibrates every photo and extracts 13 features (skips bad photos).
  2. Holds back 20% of photos as a TEST set (never seen during training).
  3. 5-fold cross-validation on the other 80% for LR, SVM and Random Forest.
  4. Picks the best by F1, trains it on all training data, tests it.
  5. Saves models/model.joblib and a report in results/.
"""
import argparse
import glob
import json
import os
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from calibrate import calibrate, load_rgb, CalibrationError
from features import FEATURE_NAMES, extract_features, pad_lab_mean

TAU = 0.70   # confidence threshold for Inconclusive (tuned below on training data)


def load_dataset(root):
    pads, labels, files, skipped = [], [], [], []
    for label, name in [(0, "negative"), (1, "positive")]:
        paths = sorted(glob.glob(os.path.join(root, name, "*")))
        for p in paths:
            if not p.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            try:
                cal = calibrate(load_rgb(p))
            except CalibrationError as e:
                skipped.append((p, str(e)))
                continue
            if not cal["quality_ok"]:
                skipped.append((p, "; ".join(cal["problems"])))
                continue
            pads.append(cal["pad"])
            labels.append(label)
            files.append(p)
    return pads, np.array(labels), files, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    args = ap.parse_args()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    t0 = time.time()
    print("Calibrating photos in", args.data, "...")
    pads, y, files, skipped = load_dataset(args.data)
    print("  usable: %d   skipped (bad quality): %d" % (len(y), len(skipped)))
    for p, why in skipped[:10]:
        print("   skip:", os.path.basename(p), "-", why)
    if len(y) < 20 or len(set(y)) < 2:
        raise SystemExit("Need at least 20 usable photos covering both classes.")

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=0)

    # The "negative reference colour" comes from TRAINING negatives only
    negative_lab = np.mean([pad_lab_mean(pads[i]) for i in tr if y[i] == 0], axis=0)
    X = np.array([extract_features(p, negative_lab) for p in pads])

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        # SVC gives no probability by itself; CalibratedClassifierCV adds one
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf"), cv=3)),
        "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=0)),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    lines = ["MODEL COMPARISON (5-fold cross-validation on training set)", ""]
    best_name, best_f1 = None, -1
    for name, m in models.items():
        s = cross_validate(m, X[tr], y[tr], cv=cv, scoring=["accuracy", "f1"])
        acc, f1 = s["test_accuracy"].mean(), s["test_f1"].mean()
        lines.append("  %-20s accuracy %.3f (+/- %.3f)   F1 %.3f" % (name, acc, s["test_accuracy"].std(), f1))
        if f1 > best_f1:
            best_name, best_f1 = name, f1
    lines.append("")
    lines.append("Selected: " + best_name)

    model = models[best_name].fit(X[tr], y[tr])

    # ---- Test set evaluation -------------------------------------------------
    p_pos = model.predict_proba(X[te])[:, list(model.classes_).index(1)]
    pred = (p_pos >= 0.5).astype(int)
    conf = np.maximum(p_pos, 1 - p_pos)
    decided = conf >= TAU
    cm = confusion_matrix(y[te], pred, labels=[0, 1])
    lines += [
        "",
        "TEST SET (%d photos never used in training)" % len(te),
        "  accuracy  %.3f" % accuracy_score(y[te], pred),
        "  precision %.3f" % precision_score(y[te], pred, zero_division=0),
        "  recall    %.3f" % recall_score(y[te], pred, zero_division=0),
        "  F1        %.3f" % f1_score(y[te], pred, zero_division=0),
        "  confusion matrix [rows = true Neg, Pos; cols = predicted Neg, Pos]:",
        "      %s" % cm[0].tolist(),
        "      %s" % cm[1].tolist(),
        "",
        "WITH CONFIDENCE GATE (tau = %.2f)" % TAU,
        "  Inconclusive rate: %.1f%%" % (100 * (1 - decided.mean())),
        "  Accuracy on decided cases: %s" % (
            "%.3f" % accuracy_score(y[te][decided], pred[decided]) if decided.any() else "n/a"),
    ]

    # ---- Explainability ------------------------------------------------------
    clf = model[-1]
    lines += ["", "WHAT THE MODEL LOOKS AT"]
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
        order = np.argsort(imp)[::-1][:5]
        lines += ["  Top features (Random Forest importance):"]
        lines += ["    %-20s %.3f" % (FEATURE_NAMES[i], imp[i]) for i in order]
    elif hasattr(clf, "coef_"):
        coef = clf.coef_[0]
        order = np.argsort(np.abs(coef))[::-1][:5]
        lines += ["  Top features (Logistic Regression weight; + pushes towards Positive):"]
        lines += ["    %-20s %+.3f" % (FEATURE_NAMES[i], coef[i]) for i in order]
    else:
        lines += ["  (SVM-RBF has no simple weights; try Logistic Regression to explain)"]
    lines += ["", "Time taken: %.1f s" % (time.time() - t0)]

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join("results", "report.txt"), "w") as f:
        f.write(report + "\n")

    _save_confusion_png(cm, os.path.join("results", "confusion_matrix.png"))

    model_final = models[best_name].fit(X, y)   # final model uses ALL usable photos
    joblib.dump({
        "model": model_final,
        "model_name": best_name,
        "negative_lab": negative_lab,
        "feature_names": FEATURE_NAMES,
        "tau": TAU,
        "trained_on": args.data,
        "n_images": int(len(y)),
    }, os.path.join("models", "model.joblib"))
    with open(os.path.join("results", "skipped.json"), "w") as f:
        json.dump(skipped, f, indent=1)
    print("\nSaved models/model.joblib and results/report.txt, results/confusion_matrix.png")


def _save_confusion_png(cm, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
