from flask import Blueprint, request, jsonify, current_app
from models.detector import analyze_image
image_bp = Blueprint("image", __name__)
ALLOWED = {"jpg","jpeg","png","webp","bmp","tiff","tif"}
@image_bp.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files: return jsonify({"error":"No file uploaded"}), 400
    f = request.files["file"]
    ext = f.filename.rsplit(".",1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED: return jsonify({"error":f"Unsupported format. Allowed: {sorted(ALLOWED)}"}), 400
    try:    return jsonify(analyze_image(f.read())), 200
    except Exception as e: current_app.logger.error(e); return jsonify({"error":str(e)}), 500
