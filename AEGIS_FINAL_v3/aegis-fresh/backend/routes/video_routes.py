import os, uuid
from flask import Blueprint, request, jsonify, current_app
from models.detector import analyze_video
video_bp = Blueprint("video", __name__)
ALLOWED = {"mp4","avi","mov","webm","mkv","flv"}
@video_bp.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files: return jsonify({"error":"No file uploaded"}), 400
    f = request.files["file"]
    ext = f.filename.rsplit(".",1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED: return jsonify({"error":f"Unsupported format."}), 400
    tmp = os.path.join(current_app.config["UPLOAD_FOLDER"], f"{uuid.uuid4()}.{ext}")
    try:
        f.save(tmp)
        return jsonify(analyze_video(tmp)), 200
    except Exception as e:
        current_app.logger.error(e); return jsonify({"error":str(e)}), 500
    finally:
        if os.path.exists(tmp): os.remove(tmp)
