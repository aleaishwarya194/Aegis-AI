from flask import Blueprint, request, jsonify, current_app
from models.detector import analyze_text
text_bp = Blueprint("text", __name__)
@text_bp.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True)
    if not data or "text" not in data: return jsonify({"error":"Send JSON: {\"text\": \"...\"}"}), 400
    text = str(data["text"]).strip()
    if len(text) < 20: return jsonify({"error":"Text too short (min 20 chars)"}), 400
    try:    return jsonify(analyze_text(text)), 200
    except Exception as e: current_app.logger.error(e); return jsonify({"error":str(e)}), 500
