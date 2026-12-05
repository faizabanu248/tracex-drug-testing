"""
features.py - Block 04: turn the corrected test-pad image into 13 numbers.

  mean and std of L*, a*, b*   (CIELAB: L = lightness, a = green-red, b = blue-yellow)
  mean and std of H, S, V      (hue is an angle, so we use a circular mean/std)
  dE  = colour distance (CIE76) between this pad and the average NEGATIVE pad

Why LAB/HSV and not RGB?  A change in lighting mostly changes L (or V),
while the actual colour (a, b, or H) stays more stable.
"""
import cv2
import numpy as np

FEATURE_NAMES = [
    "L_mean", "L_std", "a_mean", "a_std", "b_mean", "b_std",
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "deltaE_vs_negative",
]


def pad_lab_mean(pad_rgb):
    lab = cv2.cvtColor(pad_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return lab.reshape(-1, 3).mean(axis=0)


def extract_features(pad_rgb, negative_lab=None):
    """
    pad_rgb:      corrected pad image, RGB uint8
    negative_lab: average LAB colour of negative pads (from training). If None,
                  dE is set to 0 (used only while computing that average).
    Returns a numpy array of 13 features, in FEATURE_NAMES order.
    """
    f32 = pad_rgb.astype(np.float32) / 255.0
    lab = cv2.cvtColor(f32, cv2.COLOR_RGB2LAB).reshape(-1, 3)   # L 0..100, a/b about -128..127
    hsv = cv2.cvtColor(f32, cv2.COLOR_RGB2HSV).reshape(-1, 3)   # H 0..360, S/V 0..1

    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    H = np.deg2rad(hsv[:, 0])
    S, V = hsv[:, 1], hsv[:, 2]

    # circular statistics for hue (so 359 deg and 1 deg average to 0 deg, not 180)
    C, Sn = np.cos(H).mean(), np.sin(H).mean()
    h_mean = np.rad2deg(np.arctan2(Sn, C)) % 360
    R = np.clip(np.hypot(C, Sn), 1e-9, 1.0)
    h_std = np.rad2deg(np.sqrt(-2 * np.log(R)))

    lab_mean = np.array([L.mean(), a.mean(), b.mean()])
    dE = float(np.linalg.norm(lab_mean - negative_lab)) if negative_lab is not None else 0.0

    return np.array([
        L.mean(), L.std(), a.mean(), a.std(), b.mean(), b.std(),
        h_mean, h_std, S.mean(), S.std(), V.mean(), V.std(),
        dE,
    ], dtype=float)
