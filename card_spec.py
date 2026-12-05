"""
card_spec.py - The ONE place where the reference card layout is defined.

Every other file (make_card.py, calibrate.py, make_synthetic_data.py) imports
these numbers, so the printed card and the software always agree.

All positions are in MILLIMETRES on the printed card.
Origin (0, 0) is the TOP-LEFT corner of the card. x goes right, y goes down.
"""

# ---- Card size -------------------------------------------------------------
CARD_W_MM = 140.0          # card width  (fits on A4 / A6 with margin)
CARD_H_MM = 90.0           # card height

# ---- ArUco corner markers ---------------------------------------------------
# We use OpenCV's built-in 4x4 dictionary. IDs 0,1,2,3 = TL, TR, BR, BL.
ARUCO_DICT_NAME = "DICT_4X4_50"
MARKER_MM = 18.0
MARKERS = {                 # id: (x of top-left corner, y of top-left corner)
    0: (6.0, 6.0),          # top-left
    1: (116.0, 6.0),        # top-right
    2: (116.0, 66.0),       # bottom-right
    3: (6.0, 66.0),         # bottom-left
}

# ---- Colour reference patches ----------------------------------------------
# Six squares of KNOWN colour. Their measured colour in a photo tells us how
# the lighting + camera changed colours, so we can undo that change.
PATCH_MM = 12.0
PATCH_Y = 9.0
PATCH_X0 = 28.0
PATCH_STEP = 14.4           # 12 mm patch + 2.4 mm gap
# Nominal (digital) sRGB values printed on the card, 0-255.
# After printing, you can replace these with values MEASURED from a good
# daylight photo: run  python calibrate.py --measure-card photo.jpg
PATCH_NAMES = ["white", "grey", "black", "red", "green", "blue"]
PATCH_RGB = [
    (245, 245, 245),
    (128, 128, 128),
    (35, 35, 35),
    (200, 45, 45),
    (45, 160, 70),
    (45, 75, 180),
]

def patch_box(i):
    """Return (x0, y0, x1, y1) in mm for patch number i (0..5)."""
    x0 = PATCH_X0 + i * PATCH_STEP
    return (x0, PATCH_Y, x0 + PATCH_MM, PATCH_Y + PATCH_MM)

# ---- Test strip guide and test-pad target box ------------------------------
STRIP_BOX = (20.0, 44.0, 120.0, 56.0)   # long thin rectangle: lay the strip here
PAD_BOX = (64.0, 45.0, 76.0, 55.0)      # put the reacting pad INSIDE this box
PAD_ROI_FRACTION = 0.6                   # use the central 60% of the box only

# ---- Processing resolution --------------------------------------------------
# After straightening, the card is redrawn at this many pixels per millimetre.
PX_PER_MM = 10.0

def mm_to_px(v):
    return int(round(v * PX_PER_MM))

CANON_W = mm_to_px(CARD_W_MM)   # 1400 px
CANON_H = mm_to_px(CARD_H_MM)   # 900 px
