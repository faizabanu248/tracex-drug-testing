"""
make_card.py - Draws the printable reference card.

Run:   python make_card.py
Output: reference_card.png (300 DPI). Print it at 100% / "Actual size"
        on MATTE paper with a colour printer. Do NOT tick "fit to page".
"""
import cv2
import numpy as np
from PIL import Image

import card_spec as cs

DPI = 300
PX_PER_MM_PRINT = DPI / 25.4


def draw_card(px_per_mm=PX_PER_MM_PRINT, with_text=True):
    """Return the card as an RGB numpy image at the given resolution."""
    s = px_per_mm
    W, H = int(round(cs.CARD_W_MM * s)), int(round(cs.CARD_H_MM * s))
    img = np.full((H, W, 3), 252, np.uint8)            # off-white paper

    def P(v):
        return int(round(v * s))

    # thin border so you can cut it out
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (180, 180, 180), max(1, P(0.3)))

    # ArUco markers
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cs.ARUCO_DICT_NAME))
    m = P(cs.MARKER_MM)
    for mid, (x, y) in cs.MARKERS.items():
        marker = cv2.aruco.generateImageMarker(dictionary, mid, m)
        img[P(y):P(y) + m, P(x):P(x) + m] = cv2.cvtColor(marker, cv2.COLOR_GRAY2RGB)

    # colour patches
    for i, rgb in enumerate(cs.PATCH_RGB):
        x0, y0, x1, y1 = cs.patch_box(i)
        cv2.rectangle(img, (P(x0), P(y0)), (P(x1), P(y1)), rgb, -1)
        cv2.rectangle(img, (P(x0), P(y0)), (P(x1), P(y1)), (150, 150, 150), max(1, P(0.15)))

    # strip guide (dashed look) and pad target box
    x0, y0, x1, y1 = cs.STRIP_BOX
    for xx in np.arange(x0, x1, 4.0):
        cv2.line(img, (P(xx), P(y0)), (P(min(xx + 2, x1)), P(y0)), (90, 90, 90), max(1, P(0.25)))
        cv2.line(img, (P(xx), P(y1)), (P(min(xx + 2, x1)), P(y1)), (90, 90, 90), max(1, P(0.25)))
    px0, py0, px1, py1 = cs.PAD_BOX
    cv2.rectangle(img, (P(px0), P(py0)), (P(px1), P(py1)), (20, 110, 105), max(2, P(0.5)))

    if with_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        def text(t, x, y, size, color=(40, 40, 40)):
            cv2.putText(img, t, (P(x), P(y)), font, size * s / 11.8, color, max(1, P(0.25)), cv2.LINE_AA)
        text("PLACE TEST PAD IN THE GREEN BOX", 40, 64, 0.9)
        text("Field Strip Reader - Reference Card v1", 30, 36, 0.8)
        text("Print at 100% (actual size) on matte paper. Card = 140 x 90 mm", 28, 88, 0.55, (110, 110, 110))
    return img


if __name__ == "__main__":
    card = draw_card()
    Image.fromarray(card).save("reference_card.png", dpi=(DPI, DPI))
    print("Saved reference_card.png  (%d x %d px at %d DPI = %.0f x %.0f mm)"
          % (card.shape[1], card.shape[0], DPI, cs.CARD_W_MM, cs.CARD_H_MM))
    print("Check after printing: measure the card with a ruler - it must be 140 mm wide.")
