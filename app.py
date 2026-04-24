import os
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Document parsers
import PyPDF2
import docx
from pptx import Presentation
import openpyxl
import csv
import requests

app = Flask(__name__, static_folder=".", template_folder=".")
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.1-8b-instant"

ALLOWED_EXTENSIONS = {
    "pdf", "docx", "doc", "pptx", "ppt", "xlsx", "xls",
    "txt", "csv", "md", "rtf", "odt"
}


def call_groq_api(prompt: str, api_key: str, max_tokens: int = 512) -> str:
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.4,
    }
    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.HTTPError as e:
        if resp.status_code == 401:
            raise ValueError("Invalid Groq API key.")
        raise ValueError(f"API error: {e}")


# ── Document text extractors ──────────────────────────────────────────────────

def extract_pdf(path: str) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)


def extract_docx(path: str) -> str:
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def extract_pptx(path: str) -> str:
    prs = Presentation(path)
    lines = []
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                lines.append(shape.text)
    return "\n".join(lines)


def extract_xlsx(path: str) -> str:
    wb = openpyxl.load_workbook(path, data_only=True)
    lines = []
    for sheet in wb.worksheets:
        lines.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            row_text = "\t".join(str(c) if c is not None else "" for c in row)
            if row_text.strip():
                lines.append(row_text)
    return "\n".join(lines)


def extract_csv(path: str) -> str:
    lines = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            lines.append(", ".join(row))
    return "\n".join(lines)


def extract_text_file(path: str) -> str:
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text(path: str, ext: str) -> str:
    ext = ext.lower().lstrip(".")
    extractors = {
        "pdf": extract_pdf,
        "docx": extract_docx,
        "doc": extract_docx,
        "pptx": extract_pptx,
        "ppt": extract_pptx,
        "xlsx": extract_xlsx,
        "xls": extract_xlsx,
        "csv": extract_csv,
    }
    if ext in extractors:
        return extractors[ext](path)
    return extract_text_file(path)


def truncate(text: str, max_chars: int = 3500) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[document truncated for length]"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    api_key = request.form.get("api_key", "").strip()

    if not api_key:
        return jsonify({"error": "Groq API key is required"}), 400

    ext = Path(file.filename).suffix.lstrip(".").lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Unsupported file type: .{ext}"}), 400

    tmp_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(tmp_path)

    try:
        raw_text = extract_text(tmp_path, ext)
    except Exception as e:
        return jsonify({"error": f"Could not parse file: {e}"}), 500
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    if not raw_text.strip():
        return jsonify({"error": "Could not extract any text from the document."}), 400

    doc_snippet = truncate(raw_text)

    prompt = (
        f"You are an expert document analyst. "
        f"Read the following document content and produce a clear, structured summary.\n\n"
        f"DOCUMENT:\n{doc_snippet}\n\n"
        f"Provide the summary strictly in bullet points (use • as the bullet symbol). "
        f"Cover key topics, main points, and important conclusions. 6-10 bullet points max."
    )

    try:
        summary = call_groq_api(prompt, api_key, max_tokens=400)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    word_count = len(raw_text.split())
    char_count = len(raw_text)

    return jsonify({
        "summary": summary,
        "word_count": word_count,
        "char_count": char_count,
        "doc_text": doc_snippet,
        "filename": file.filename,
    })


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = (data.get("question") or "").strip()
    doc_text = (data.get("doc_text") or "").strip()
    api_key = (data.get("api_key") or "").strip()

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    if not doc_text:
        return jsonify({"error": "No document context found. Please upload a document first."}), 400
    if not api_key:
        return jsonify({"error": "API key missing"}), 400

    prompt = (
        f"You are a helpful document Q&A assistant. "
        f"Answer the question based ONLY on the provided document content. "
        f"If the answer is not in the document, say so clearly.\n\n"
        f"DOCUMENT:\n{doc_text}\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer in bullet points using • as the bullet symbol. Be concise and accurate."
    )

    try:
        answer = call_groq_api(prompt, api_key, max_tokens=300)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    return jsonify({"answer": answer})


if __name__ == "__main__":
    app.run(debug=True, port=5000)