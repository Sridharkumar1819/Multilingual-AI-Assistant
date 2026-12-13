from pathlib import Path
from uuid import uuid4
from docx import Document
from docx.shared import Pt

DOC_DIR = Path(__file__).resolve().parent.parent / "uploads"
DOC_DIR.mkdir(exist_ok=True)

def create_result_docx(result: str, operation: str, target_language: str, detected_language: str) -> Path:
    filename = f"multilingual_result_{uuid4().hex}.docx"
    path = DOC_DIR / filename
    doc = Document()
    title = doc.add_heading("Multilingual AI Assistant - Result", level=1)
    p = doc.add_paragraph()
    p.add_run("Operation: ").bold = True
    p.add_run(operation.title())
    p = doc.add_paragraph()
    p.add_run("Detected Language: ").bold = True
    p.add_run(detected_language)
    p = doc.add_paragraph()
    p.add_run("Output Language: ").bold = True
    p.add_run(target_language)
    doc.add_heading("Result", level=2)
    for paragraph in result.split("\n"):
        doc.add_paragraph(paragraph.strip())
    doc.save(path)
    return path
