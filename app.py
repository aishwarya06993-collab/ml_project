#!/usr/bin/env python3
"""
app.py
Production-ready Flask entry point for the 3D Heart Patient Visualization System.
Wraps main.py logic with deployment-friendly configuration.

Deploy:
  gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120 --workers 2

Environment variables:
  PORT      — port to listen on (default: 5000)
  DEBUG     — enable Flask debug mode (default: false)
  SECRET_KEY — Flask secret key (set in production)
"""

import os
import sys
import logging
from pathlib import Path

# ── Dependency check ──────────────────────────────────────────────────────
MISSING = []
try:
    from flask import Flask, request, jsonify, send_from_directory
    from flask_cors import CORS
except ImportError:
    MISSING.append("flask flask-cors")

try:
    import cv2
    import numpy as np
except ImportError:
    MISSING.append("opencv-python numpy")

if MISSING:
    print(f"\n✗ Missing dependencies. Run: pip install {' '.join(MISSING)}\n")
    sys.exit(1)

# ── Local imports ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from backend.analyzer   import VideoAnalyzer
from backend.nlp_parser import NLPParser
from backend.report     import (
    PatientInfo, PatientSession, AnalysisResult, Finding,
    create_session, get_session, update_session, session_to_response,
)

# ── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("HeartServer")

# ── App setup ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

# ══════════════════════════════════════════════════════════════════════════
#  STATIC FILES
# ══════════════════════════════════════════════════════════════════════════

@app.route("/")
def serve_index():
    return send_from_directory(str(BASE_DIR), "patient.html")

@app.route("/<path:filename>")
def serve_static(filename):
    target = BASE_DIR / filename
    if target.is_file():
        return send_from_directory(str(BASE_DIR), filename)
    return jsonify({"error": "Not found"}), 404

# ══════════════════════════════════════════════════════════════════════════
#  API: HEALTH
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "service": "3D Heart Visualization API"})

# ══════════════════════════════════════════════════════════════════════════
#  API: PATIENT
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/patient", methods=["POST"])
def save_patient():
    data = request.get_json(force=True) or {}
    required = ["name", "patient_id", "age", "gender", "report_date"]
    missing  = [k for k in required if not data.get(k)]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        patient = PatientInfo(
            name        = str(data["name"]).strip(),
            patient_id  = str(data["patient_id"]).strip(),
            age         = int(data["age"]),
            gender      = str(data["gender"]).strip(),
            report_date = str(data["report_date"]).strip(),
        )
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid data: {e}"}), 400

    session = create_session()
    session.patient = patient
    update_session(session)
    logger.info(f"Session created: {session.session_id} — {patient.name}")
    return jsonify({"session_id": session.session_id}), 201

# ══════════════════════════════════════════════════════════════════════════
#  API: VIDEO UPLOAD + ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/upload/<session_id>", methods=["POST"])
def upload_video(session_id):
    session = get_session(session_id)
    if not session:
        return jsonify({"error": "Session not found"}), 404

    if "video" not in request.files:
        return jsonify({"error": "No video file in request (field name: 'video')"}), 400

    video_file = request.files["video"]
    if not video_file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(video_file.filename).suffix.lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv"):
        return jsonify({"error": "Unsupported format. Use MP4, AVI, MOV, or MKV."}), 400

    tmp_path = UPLOAD_DIR / f"{session_id}{ext}"
    video_file.save(str(tmp_path))
    session.video_filename = video_file.filename
    logger.info(f"Video saved: {tmp_path} ({tmp_path.stat().st_size // 1024} KB)")

    try:
        analyzer = VideoAnalyzer(str(tmp_path), sample_frames=40)
        result   = analyzer.analyze()
    except Exception as e:
        logger.exception("Analysis failed")
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500
    finally:
        try:
            tmp_path.unlink()
        except Exception:
            pass

    findings_objs = [
        Finding(
            structure   = f["structure"],
            category    = f["category"],
            severity    = f["severity"],
            ratio       = f["ratio"],
            color       = f["color"],
            description = f["description"],
            zone        = f.get("zone", {}),
        )
        for f in result.get("findings", [])
    ]

    session.analysis = AnalysisResult(
        frames_analyzed = result["frames_analyzed"],
        findings        = findings_objs,
        preview_frame   = result.get("preview_frame", ""),
    )
    update_session(session)
    logger.info(f"Analysis complete: {len(findings_objs)} findings for {session_id}")
    return jsonify(session_to_response(session)), 200

# ══════════════════════════════════════════════════════════════════════════
#  API: NLP REPORT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/report/<session_id>", methods=["POST"])
def analyze_report(session_id):
    session = get_session(session_id)
    if not session:
        return jsonify({"error": "Session not found"}), 404

    data = request.get_json(force=True) or {}
    report_text = data.get("report_text", "")

    if not report_text or not report_text.strip():
        return jsonify({"error": "report_text is required"}), 400
    if len(report_text) > 10000:
        return jsonify({"error": "report_text exceeds 10000 characters"}), 400

    try:
        parser   = NLPParser()
        findings = parser.parse(report_text)
        pretty   = parser.pretty_print(findings)
    except Exception as e:
        logger.exception("NLP parsing failed")
        return jsonify({"error": str(e)}), 500

    findings_objs = [
        Finding(
            structure    = f["structure"],
            category     = f["category"],
            severity     = f["severity"],
            ratio        = f["ratio"],
            color        = f["color"],
            description  = f["description"],
            zone         = f.get("zone", {}),
            severity_pct = f.get("severity_pct", 0),
            inferred     = f.get("inferred", False),
            clamped      = f.get("clamped", False),
        )
        for f in findings
    ]

    session.analysis       = AnalysisResult(frames_analyzed=0, findings=findings_objs, preview_frame=None)
    session.source         = "nlp"
    session.report_text    = report_text
    session.pretty_summary = pretty
    update_session(session)
    logger.info(f"NLP complete: {len(findings_objs)} findings for {session_id}")

    response = session_to_response(session)
    if not findings_objs:
        response["message"] = "No recognizable coronary findings detected in the report text."
    return jsonify(response), 200

# ══════════════════════════════════════════════════════════════════════════
#  API: GET SESSION
# ══════════════════════════════════════════════════════════════════════════

@app.route("/api/session/<session_id>", methods=["GET"])
def get_session_data(session_id):
    session = get_session(session_id)
    if not session:
        return jsonify({"error": "Session not found"}), 404
    return jsonify(session_to_response(session)), 200

# ══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT (local dev only — use gunicorn in production)
# ══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    PORT  = int(os.environ.get("PORT", 5000))
    DEBUG = os.environ.get("DEBUG", "false").lower() == "true"
    print(f"\n  3D Heart API running → http://localhost:{PORT}\n")
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG, use_reloader=False)
