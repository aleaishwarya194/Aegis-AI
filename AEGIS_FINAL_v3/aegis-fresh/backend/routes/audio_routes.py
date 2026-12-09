from flask import Blueprint, request, jsonify, current_app
from models.detector import analyze_audio
audio_bp = Blueprint("audio", __name__)
ALLOWED = {"mp3","wav","flac","ogg","aac","m4a","opus"}
@audio_bp.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files: return jsonify({"error":"No file uploaded"}), 400
    f = request.files["file"]
    ext = f.filename.rsplit(".",1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED: return jsonify({"error":f"Unsupported format."}), 400
    try:    return jsonify(analyze_audio(f.read())), 200
    except Exception as e: current_app.logger.error(e); return jsonify({"error":str(e)}), 500
