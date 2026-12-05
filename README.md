# TraceX – Digital Companion for Field Drug Testing

> Smart India Hackathon 2026 · Selected in Internal Round · Team TraceX (6 members)

TraceX digitises field drug testing for law enforcement. Officers run a colour-based drug test kit, take a photo with the mobile app, and get an on-device result. Each record is stored as a tamper-proof entry and synced to a central web dashboard.

## Features

- **On-device result classification.** OpenCV colour calibration plus a TensorFlow Lite model read the test kit's colour change, with no internet needed.
- **Offline-first.** Records are saved locally in SQLite and synced to PostgreSQL when the device is back online.
- **Tamper-proof records.** Each test record is hashed with SHA-256, so any later change can be detected.
- **Web dashboard.** Supervisors can view and track test records from all field devices.

## Tech Stack

| Layer | Tools |
|---|---|
| Mobile app | Flutter (Dart) |
| Computer vision / ML | OpenCV, TensorFlow Lite |
| Backend | FastAPI (Python) |
| Database | SQLite (on device), PostgreSQL (server) |
| Security | SHA-256 hashing |

## How It Works

```
Test kit photo → Colour calibration (OpenCV) → Classification (TFLite)
      → Saved locally (SQLite) + SHA-256 hash → Sync → FastAPI → PostgreSQL → Web dashboard
```

## Screenshots

<!-- Add 2–3 screenshots of the app and dashboard here -->

## My Role

Team Lead. I coordinated the team of 6 and built the on-device colour calibration and classification pipeline.

## Team

Team TraceX: Dr. Ambedkar Institute of Technology, Bengaluru# tracex-drug-testing
