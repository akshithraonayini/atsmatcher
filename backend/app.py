from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from matcher import compute_scores, extract_text

app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/api/match", methods=["POST"])
def match_resume_jd():

    if "resume" not in request.files or "jd" not in request.files:
        return jsonify({"error": "Both resume and JD files are required"}), 400
    resume_file = request.files["resume"]
    jd_file = request.files["jd"]

    resume_path = os.path.join(app.config["UPLOAD_FOLDER"], resume_file.filename)
    jd_path = os.path.join(app.config["UPLOAD_FOLDER"], jd_file.filename)

    resume_file.save(resume_path)
    jd_file.save(jd_path)

    resume_text = extract_text(resume_path)
    jd_text = extract_text(jd_path)

    results = compute_scores(resume_text, jd_text)
    return jsonify(results)

if __name__ == "__main__":
    app.run(debug=True)
