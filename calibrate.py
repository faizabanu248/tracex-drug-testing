"""
calibrate.py - Blocks 02 and 03 of the block diagram.

  1. Find the 4 ArUco markers on the card.
  2. Perspective-warp ("rectify") the photo so the card is flat and straight.
  3. Measure the 6 colour patches and fit a 3x3 colour-correction matrix.
  4. Apply the matrix and cut out the test pad region.
  5. Run quality checks (markers found, sharpness, glare, colour fit).

Extra tool:  python calibrate.py --measure-card photo.jpg
  Measures the patch colours of YOUR printed card in a good daylight photo
  and saves them to measured_patches.json. These become the colour targets.
"""
import json
import os
import sys

import cv2
import numpy as np

import card_spec as cs

# ---------- Quality-check thresholds (tune these on your real photos) -------
MIN_WIDTH, MIN_HEIGHT = 1280, 720   # input resolution (either orientation)
BLUR_MIN = 30.0                      # variance of Laplacian on the rectified card (tune!)
GLARE_MAX = 0.05                     # max fraction of blown-out pixels in pad
FIT_ERROR_MAX = 0.08                 # max mean colour error after correction (0-1 scale)

MEASURED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measured_patches.json")


class CalibrationError(Exception):
    """Raised when the card cannot be found at all."""


# ---------- sRGB <-> linear helpers -----------------------------------------
# Light mixes LINEARLY, but camera images are gamma-encoded (sRGB).
# So we undo the gamma, correct colours, then re-apply the gamma.
def srgb_to_linear(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def target_patch_rgb():
    """Colour targets (0-1 sRGB). Uses measured values if you created them."""
    if os.path.exists(MEASURED_FILE):
        with open(MEASURED_FILE) as f:
            return np.array(json.load(f)["patch_rgb"], float) / 255.0
    return np.array(cs.PATCH_RGB, float) / 255.0


# ---------- Step 1 + 2: find markers and rectify ----------------------------
def find_card_corners(img_rgb):
    """Return {marker_id: 4x2 corner array} for markers 0-3 that were found."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cs.ARUCO_DICT_NAME))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    found = {}
    if ids is not None:
        for c, i in zip(corners, ids.flatten()):
            if int(i) in cs.MARKERS:
                found[int(i)] = c.reshape(4, 2)
    return found


def rectify(img_rgb, found):
    """Warp the photo so the card fills a CANON_W x CANON_H image."""
    src, dst = [], []
    m = cs.MARKER_MM
    for mid, (x, y) in cs.MARKERS.items():
        if mid not in found:
            continue
        # ArUco gives corners in order TL, TR, BR, BL of each marker
        ideal = [(x, y), (x + m, y), (x + m, y + m), (x, y + m)]
        for (ix, iy), (px, py) in zip(ideal, found[mid]):
            src.append((px, py))
            dst.append((ix * cs.PX_PER_MM, iy * cs.PX_PER_MM))
    H, _ = cv2.findHomography(np.array(src, np.float32), np.array(dst, np.float32), cv2.RANSAC, 5.0)
    if H is None:
        raise CalibrationError("Could not compute perspective transform")
    return cv2.warpPerspective(img_rgb, H, (cs.CANON_W, cs.CANON_H), flags=cv2.INTER_AREA)


def _crop_mm(img, box, shrink=0.6):
    """Cut the central `shrink` fraction of a box given in mm."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2
    return img[cs.mm_to_px(cy - hh):cs.mm_to_px(cy + hh), cs.mm_to_px(cx - hw):cs.mm_to_px(cx + hw)]


def measure_patches(card_rgb):
    """Median colour of each patch, 0-1 sRGB, shape (6, 3)."""
    vals = []
    for i in range(len(cs.PATCH_RGB)):
        roi = _crop_mm(card_rgb, cs.patch_box(i), 0.6).reshape(-1, 3)
        vals.append(np.median(roi, axis=0))
    return np.array(vals, float) / 255.0


# ---------- Step 3: colour-correction matrix --------------------------------
def fit_color_matrix(measured, target):
    """
    Solve  measured_lin @ M  ~=  target_lin  for a 3x3 matrix M (least squares).
    6 patches x 3 channels = 18 equations, 9 unknowns -> over-determined, good.
    """
    A = srgb_to_linear(measured)
    B = srgb_to_linear(target)
    M, *_ = np.linalg.lstsq(A, B, rcond=None)
    corrected = linear_to_srgb(A @ M)
    fit_error = float(np.mean(np.abs(corrected - target)))
    return M, fit_error


def apply_color_matrix(img_rgb_uint8, M):
    lin = srgb_to_linear(img_rgb_uint8.astype(np.float32) / 255.0)
    out = linear_to_srgb(lin.reshape(-1, 3) @ M).reshape(img_rgb_uint8.shape)
    return (out * 255).astype(np.uint8)


# ---------- Full calibration step -------------------------------------------
def calibrate(img_rgb):
    """
    Input: photo as RGB uint8 array.
    Output: dict with corrected pad image, corrected card, and quality checks.
    """
    checks = {}
    h, w = img_rgb.shape[:2]
    checks["resolution_ok"] = (max(h, w) >= MIN_WIDTH and min(h, w) >= MIN_HEIGHT)

    found = find_card_corners(img_rgb)
    checks["markers_found"] = len(found)
    if len(found) < 2:
        raise CalibrationError("Reference card not found (only %d of 4 markers visible)" % len(found))

    card = rectify(img_rgb, found)

    gray = cv2.cvtColor(card, cv2.COLOR_RGB2GRAY)
    checks["sharpness"] = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)

    pad_raw = _crop_mm(card, cs.PAD_BOX, cs.PAD_ROI_FRACTION)
    checks["glare_fraction"] = round(float(np.mean(pad_raw.max(axis=2) >= 250)), 3)

    measured = measure_patches(card)
    M, fit_error = fit_color_matrix(measured, target_patch_rgb())
    checks["color_fit_error"] = round(fit_error, 4)

    card_corr = apply_color_matrix(card, M)
    pad_corr = _crop_mm(card_corr, cs.PAD_BOX, cs.PAD_ROI_FRACTION)

    problems = []
    if not checks["resolution_ok"]:
        problems.append("image smaller than %dx%d" % (MIN_WIDTH, MIN_HEIGHT))
    if checks["markers_found"] < 4:
        problems.append("only %d of 4 markers found" % checks["markers_found"])
    if checks["sharpness"] < BLUR_MIN:
        problems.append("image is blurry")
    if checks["glare_fraction"] > GLARE_MAX:
        problems.append("glare on test pad")
    if fit_error > FIT_ERROR_MAX:
        problems.append("colour patches unreadable (covered or shadowed?)")

    return {
        "pad": pad_corr,
        "card_corrected": card_corr,
        "card_raw": card,
        "color_matrix": M,
        "checks": checks,
        "problems": problems,
        "quality_ok": len(problems) == 0,
    }


def load_rgb(path_or_bytes):
    """Read an image from a file path or raw bytes, return RGB uint8."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(path_or_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise CalibrationError("File is not a readable image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--measure-card":
        img = load_rgb(sys.argv[2])
        found = find_card_corners(img)
        if len(found) < 4:
            sys.exit("Need all 4 markers visible; found %d" % len(found))
        vals = (measure_patches(rectify(img, found)) * 255).round().astype(int).tolist()
        with open(MEASURED_FILE, "w") as f:
            json.dump({"patch_names": cs.PATCH_NAMES, "patch_rgb": vals}, f, indent=2)
        print("Saved measured patch colours to", MEASURED_FILE)
        for n, v in zip(cs.PATCH_NAMES, vals):
            print("  %-6s %s" % (n, v))
    elif len(sys.argv) == 2:
        res = calibrate(load_rgb(sys.argv[1]))
        print("Checks:", res["checks"])
        print("Problems:", res["problems"] or "none")
        cv2.imwrite("debug_card_corrected.jpg", cv2.cvtColor(res["card_corrected"], cv2.COLOR_RGB2BGR))
        print("Saved debug_card_corrected.jpg - open it to see the straightened, corrected card.")
    else:
        print(__doc__)
