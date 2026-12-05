"""
make_synthetic_data.py - Creates FAKE practice photos so you can test the
whole pipeline before you have real photos.

    python make_synthetic_data.py            # 150 positive + 150 negative
    python make_synthetic_data.py --n 50     # fewer, faster

Each fake photo = the reference card + a strip whose pad is yellowish
(negative) or purplish (positive), then randomly tilted, coloured by a
random light source, darkened/brightened, noised and slightly blurred.

IMPORTANT: accuracy on this data proves the code works, NOT that the
project works. Report results only from REAL photos.
"""
import argparse
import os

import cv2
import numpy as np

import card_spec as cs
from make_card import draw_card

rng = np.random.default_rng(42)

# Pad colours (sRGB) for the two classes - like a strip turning yellow -> purple
NEG_BASE = np.array([228, 196, 92])
POS_BASE = np.array([150, 80, 140])

LIGHTS = {                       # rough colour of common light sources (R, G, B gain)
    "daylight": (1.00, 1.00, 1.00),
    "warm_bulb": (1.00, 0.82, 0.58),
    "white_led": (0.92, 0.98, 1.08),
    "tubelight": (0.90, 1.00, 0.97),
}


def lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def gam(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def make_photo(label, card):
    img = card.copy()
    s = cs.PX_PER_MM
    P = lambda v: int(round(v * s))

    # strip paper and pad colour
    x0, y0, x1, y1 = cs.STRIP_BOX
    cv2.rectangle(img, (P(x0 + 2), P(y0 + 2.5)), (P(x1 - 2), P(y1 - 2.5)), (238, 234, 222), -1)
    t = rng.uniform(0.0, 0.48) if label == 0 else rng.uniform(0.52, 1.0)   # reaction strength
    pad = (1 - t) * NEG_BASE + t * POS_BASE + rng.normal(0, 10, 3)
    px0, py0, px1, py1 = cs.PAD_BOX
    dx, dy = rng.uniform(-0.8, 0.8, 2)
    cv2.rectangle(img, (P(px0 + 1 + dx), P(py0 + 1 + dy)), (P(px1 - 1 + dx), P(py1 - 1 + dy)),
                  tuple(int(v) for v in np.clip(pad, 0, 255)), -1)

    # place card on a random table-coloured background with random perspective
    H, W = 1200, 1700
    bg = np.full((H, W, 3), rng.integers(60, 200, 3), np.uint8)
    bg = cv2.add(bg, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
    ch, cw = img.shape[:2]
    scale = rng.uniform(0.75, 1.05)
    cx, cy = W / 2 + rng.uniform(-120, 120), H / 2 + rng.uniform(-80, 80)
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    hw, hh = cw * scale / 2, ch * scale / 2
    dst = np.float32([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
    dst += rng.normal(0, 25, dst.shape).astype(np.float32)          # tilt
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), Hm, (W, H))
    photo = np.where(mask[..., None] > 0, warped, bg)

    # lighting: colour cast + brightness + a soft gradient shadow, applied in linear light
    light = np.array(LIGHTS[rng.choice(list(LIGHTS))]) * rng.uniform(0.95, 1.05, 3)
    gain = rng.uniform(0.55, 1.1)
    gx = np.linspace(rng.uniform(0.8, 1.0), rng.uniform(0.8, 1.0), W)[None, :, None]
    f = lin(photo.astype(np.float32) / 255.0) * light * gain * gx
    photo = gam(f)
    photo = photo + rng.normal(0, 0.012, photo.shape)                  # sensor noise
    photo = (np.clip(photo, 0, 1) * 255).astype(np.uint8)
    k = int(rng.choice([1, 1, 3, 3, 5, 9], p=[0.25, 0.2, 0.2, 0.2, 0.1, 0.05]))
    if k > 1:
        photo = cv2.GaussianBlur(photo, (k, k), 0)
    return photo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="images per class")
    ap.add_argument("--out", default="dataset_synthetic")
    args = ap.parse_args()

    card = draw_card(px_per_mm=cs.PX_PER_MM, with_text=True)
    for label, name in [(0, "negative"), (1, "positive")]:
        folder = os.path.join(args.out, name)
        os.makedirs(folder, exist_ok=True)
        for i in range(args.n):
            photo = make_photo(label, card)
            cv2.imwrite(os.path.join(folder, "%s_%03d.jpg" % (name, i)),
                        cv2.cvtColor(photo, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("Wrote %d images to %s" % (args.n, folder))


if __name__ == "__main__":
    main()
