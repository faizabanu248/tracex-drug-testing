# Saathi – AI-Assisted Digital Reader for Field Drug Testing

> 3rd-year ECE mini project (22ECM506), Dr. Ambedkar Institute of Technology, Bengaluru
> Inspired by Smart India Hackathon 2026 problem statement SIH26231, "Digital Companion for Field Drug Testing"

Field drug-test kits show a colour change that officers read by eye, which makes results subjective. Saathi reads the colour from a phone photo instead. It corrects for lighting, classifies the result as **Positive / Negative / Inconclusive** with a confidence score, and stores a tamper-evident record.

> ⚠️ **Academic prototype.** pH indicator strips are used as a safe stand-in for drug-test pads. This is not a drug test and not forensic evidence.

## How It Works

1. **Capture.** Photograph the strip lying on a printed reference card.
2. **Detect the card.** OpenCV finds the card's 4 ArUco corner markers and straightens the card with a homography (perspective warp).
3. **Quality checks.** Rejects blurry photos, glare and missing markers.
4. **Colour correction.** A 3×3 colour-correction matrix, fitted by least squares to the card's 6 colour patches, removes lighting and camera tint.
5. **Feature extraction.** 13 numbers per pad: mean and standard deviation of L, a, b (LAB) and H, S, V (HSV), plus ΔE distance from a typical negative pad.
6. **Classification.** An SVM (RBF kernel, scikit-learn) predicts Positive or Negative. Results below the confidence threshold (default 70%) are marked **Inconclusive**.
7. **Record.** Each test is saved in SQLite with a timestamp, operator ID and SHA-256 hash of the original photo.
8. **Verify.** Re-upload a photo to check that it matches the stored hash.

## Features

- Web app with New test, History and Verify pages
- Photo upload or camera capture from a phone browser
- Refuses to guess on bad photos: quality gate plus confidence gate

## Tech Stack

| Part | Tools |
|---|---|
| Image processing | Python, OpenCV (ArUco, homography), NumPy |
| Machine learning | scikit-learn (SVM) |
| Web app | Flask, HTML/CSS/JavaScript |
| Database | SQLite |
| Integrity | SHA-256 hashing |

## Run It

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python make_card.py          # print the reference card
python train.py              # train on photos in dataset/positive and dataset/negative
python app.py                # then open the link shown in the terminal
```

## Screenshots

<!-- Add screenshots of New test, a result and the History page -->

## Team

Faiza Banu · Bhoomika S
Guide: Dr. H. Umadevi
