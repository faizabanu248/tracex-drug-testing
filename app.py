"""
app.py - Blocks 07 and 08: the web app, records and verification.

Run:   python app.py
Then open  http://localhost:5000  on the laptop, or
           http://<laptop-IP>:5000 on a phone connected to the SAME Wi-Fi.

Pages:  /          capture or upload a test photo
        /history   searchable list of all records
        /verify    re-upload an image to prove it is unchanged
API:    POST /api/test      (form fields: image, operator)
        GET  /api/records   (?q=text&result=Positive)
        POST /api/verify    (form fields: record_id, image)
"""
import base64
import hashlib
import os
import sqlite3
from datetime import datetime, timezone

import cv2
from flask import Flask, abort, g, jsonify, render_template, request, send_file

from pipeline import analyze, load_bundle

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
DB_PATH = os.path.join(DATA_DIR, "records.db")
os.makedirs(IMG_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024     # 10 MB upload limit
BUNDLE = load_bundle()


# ---------------- Database --------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,      -- server clock, UTC, ISO-8601
    operator    TEXT,
    result      TEXT NOT NULL,      -- Positive / Negative / Inconclusive
    confidence  REAL,
    sha256      TEXT NOT NULL,      -- hash of the ORIGINAL uploaded bytes
    image_path  TEXT NOT NULL,
    notes       TEXT                -- reasons for Inconclusive, if any
);
"""


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.executescript(SCHEMA)
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------- Pages -----------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", model_ready=BUNDLE is not None,
                           model_name=BUNDLE["model_name"] if BUNDLE else None)


@app.route("/history")
def history():
    return render_template("history.html")


@app.route("/verify")
def verify_page():
    return render_template("verify.html")


@app.route("/images/<int:rid>")
def image(rid):
    row = db().execute("SELECT image_path FROM records WHERE id=?", (rid,)).fetchone()
    if row is None:
        abort(404)
    return send_file(os.path.join(BASE, row["image_path"]))


# ---------------- API -------------------------------------------------------
@app.post("/api/test")
def api_test():
    if BUNDLE is None:
        return jsonify(error="No trained model. Run  python train.py  first."), 503
    f = request.files.get("image")
    if f is None or f.filename == "":
        return jsonify(error="No image uploaded"), 400
    raw = f.read()
    operator = (request.form.get("operator") or "").strip()[:80]

    # Block 07: hash + timestamp, taken BEFORE any processing
    digest = sha256_hex(raw)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

    out = analyze(raw, BUNDLE)

    ext = os.path.splitext(f.filename)[1].lower() or ".jpg"
    cur = db().execute(
        "INSERT INTO records (timestamp, operator, result, confidence, sha256, image_path, notes)"
        " VALUES (?,?,?,?,?,?,?)",
        (ts, operator, out["result"], out["confidence"], digest, "", "; ".join(out["problems"])))
    rid = cur.lastrowid
    rel_path = os.path.join("data", "images", "%06d%s" % (rid, ext))
    with open(os.path.join(BASE, rel_path), "wb") as fh:
        fh.write(raw)                                    # store the exact original bytes
    db().execute("UPDATE records SET image_path=? WHERE id=?", (rel_path, rid))
    db().commit()

    preview = None
    if out["card_corrected"] is not None:
        small = cv2.resize(out["card_corrected"], (700, 450))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        preview = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    return jsonify(id=rid, timestamp=ts, operator=operator, sha256=digest,
                   result=out["result"], confidence=out["confidence"],
                   p_positive=out["p_positive"], checks=out["checks"],
                   problems=out["problems"], features=out.get("features"),
                   preview=preview)


@app.get("/api/records")
def api_records():
    q = "%" + request.args.get("q", "").strip() + "%"
    result = request.args.get("result", "")
    sql = ("SELECT id, timestamp, operator, result, confidence, sha256, notes FROM records"
           " WHERE (operator LIKE ? OR timestamp LIKE ? OR sha256 LIKE ?)")
    params = [q, q, q]
    if result:
        sql += " AND result = ?"
        params.append(result)
    sql += " ORDER BY id DESC LIMIT 500"
    rows = [dict(r) for r in db().execute(sql, params).fetchall()]
    return jsonify(rows)


@app.post("/api/verify")
def api_verify():
    rid = request.form.get("record_id", type=int)
    f = request.files.get("image")
    if rid is None or f is None:
        return jsonify(error="Give a record ID and an image"), 400
    row = db().execute("SELECT sha256, timestamp, result FROM records WHERE id=?", (rid,)).fetchone()
    if row is None:
        return jsonify(error="No record with ID %d" % rid), 404
    new_hash = sha256_hex(f.read())
    return jsonify(record_id=rid, stored_hash=row["sha256"], uploaded_hash=new_hash,
                   match=(new_hash == row["sha256"]), recorded_at=row["timestamp"],
                   result=row["result"])


if __name__ == "__main__":
    if BUNDLE is None:
        print("WARNING: models/model.joblib not found - run  python train.py  first.")
    else:
        print("Loaded model: %s (trained on %s, %d images)"
              % (BUNDLE["model_name"], BUNDLE["trained_on"], BUNDLE["n_images"]))
    # host 0.0.0.0 = reachable from other devices on the same Wi-Fi
    app.run(host="0.0.0.0", port=5000, debug=False)
