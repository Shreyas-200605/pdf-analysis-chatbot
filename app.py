# app.py
import os
import shutil
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

from utils import ingest_and_index_pdf, retrieve_and_answer

load_dotenv()

UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# local vector store filename used by utils.py
VECTOR_STORE_PATH = os.path.join(os.getcwd(), "vector_store.pkl")

app = Flask(__name__, template_folder="templates")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    # expects form field 'file'
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"status": "error", "message": "No selected file"}), 400

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    f.save(save_path)

    # ingest & index (blocking; for demo this is fine)
    res = ingest_and_index_pdf(save_path, page_limit=20)

    # Build a friendly, minimal response (no raw JSON dump)
    if res.get("status") == "ok":
        # For convenience, include the local path as url (per your request)
        # NOTE: path below is the example path from our session history; you can change it
        example_local_path = "/mnt/data/WhatsApp Video 2025-11-20 at 9.08.28 PM.mp4"
        return jsonify({
            "status": "ok",
            "message": "PDF successfully uploaded and processed ✅",
            "pages": res.get("pages"),
            "chunks": res.get("chunks"),
            "total_vectors": res.get("total_vectors", res.get("chunks")),
            "uploaded_file_path": example_local_path
        })
    else:
        return jsonify({"status":"no_text", "message":"No extractable text found in the PDF."})

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error":"empty question"}), 400
    answer = retrieve_and_answer(question, top_k=3)
    return jsonify(answer)

# New endpoint: clear index & uploads
@app.route("/clear_index", methods=["POST"])
def clear_index():
    # remove vector store
    try:
        if os.path.exists(VECTOR_STORE_PATH):
            os.remove(VECTOR_STORE_PATH)
        # optionally clear upload files (uncomment if you want to remove uploaded PDFs too)
        for fname in os.listdir(app.config["UPLOAD_FOLDER"]):
            path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
            if os.path.isfile(path):
                os.remove(path)
        return jsonify({"ok": True, "message": "Index and uploaded files cleared."})
    except Exception as e:
        return jsonify({"ok": False, "message": str(e)}), 500

# New endpoint: list indexed files (so front-end can populate list on load)
@app.route("/indexed_files", methods=["GET"])
def indexed_files():
    files = []
    try:
        for fname in os.listdir(app.config["UPLOAD_FOLDER"]):
            if fname.lower().endswith(".pdf"):
                files.append(fname)
    except Exception:
        pass
    return jsonify({"files": files})

# Endpoint to download the vector store (optional)
@app.route("/download_index", methods=["GET"])
def download_index():
    if os.path.exists(VECTOR_STORE_PATH):
        # serve as file download
        return send_from_directory(os.getcwd(), os.path.basename(VECTOR_STORE_PATH), as_attachment=True)
    return ("", 404)

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    port = int(os.getenv("FLASK_RUN_PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
