import os, sys
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from flask import Flask, jsonify, send_file

app = Flask(__name__)

# CORS — every response gets these headers, no exceptions
@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"]  = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# Pre-flight OPTIONS handler
@app.route("/api/<path:p>", methods=["OPTIONS"])
def preflight(p):
    from flask import make_response
    r = make_response("", 200)
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type, Accept"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return r

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = os.path.join(BASE, "uploads")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ── Serve the frontend HTML directly from Flask ────────────────────────────────
# This eliminates ALL CORS issues — browser and server are on same origin
@app.route("/")
def index():
    html_path = os.path.join(BASE, "..", "index.html")
    if os.path.exists(html_path):
        return send_file(os.path.abspath(html_path))
    return jsonify({"status": "running", "open": "http://localhost:5000/"})

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "AEGIS AI v1.0"})

# Register blueprints
from routes.image_routes import image_bp
from routes.video_routes import video_bp
from routes.audio_routes import audio_bp
from routes.text_routes  import text_bp

app.register_blueprint(image_bp, url_prefix="/api/image")
app.register_blueprint(video_bp, url_prefix="/api/video")
app.register_blueprint(audio_bp, url_prefix="/api/audio")
app.register_blueprint(text_bp,  url_prefix="/api/text")

@app.errorhandler(404)
def e404(e): return jsonify({"error": "Not found"}), 404
@app.errorhandler(413)
def e413(e): return jsonify({"error": "File too large (max 200 MB)"}), 413
@app.errorhandler(500)
def e500(e): return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print()
    print("=" * 50)
    print("  AEGIS AI is running!")
    print()
    print("  >>> Open this in your browser:")
    print("  >>> http://localhost:5000")
    print()
    print("  DO NOT open index.html directly.")
    print("  Always use http://localhost:5000")
    print("=" * 50)
    print()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
