from pathlib import Path
import io
import re

import fitz
from docx import Document
import pytesseract
from PIL import Image

from app.services.speech import speech_to_text

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if Path(TESSERACT_PATH).exists():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".webm"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


def clean_extracted_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_txt(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "cp1252"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            pass
    return raw.decode("utf-8", errors="replace")


def extract_docx(path: Path) -> str:
    doc = Document(path)
    parts = []
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    for section in doc.sections:
        for paragraph in section.header.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())
        for paragraph in section.footer.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())
    return clean_extracted_text("\n".join(parts))


def available_ocr_languages() -> str:
    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception:
        installed = {"eng"}
    wanted = ["eng", "hin", "tel", "tam", "kan", "mal", "ben", "spa", "fra", "deu"]
    selected = [x for x in wanted if x in installed]
    return "+".join(selected) or "eng"


def ocr_page(page) -> str:
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(
        image,
        lang=available_ocr_languages(),
        config="--psm 6",
    ).strip()


def extract_pdf(path: Path) -> str:
    doc = fitz.open(path)
    pages = []
    try:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"[Page {page_number}]\n{text}")

        result = clean_extracted_text("\n\n".join(pages))
        if len(result) >= 20:
            return result

        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            raise RuntimeError(
                "This PDF appears to be scanned/image-based. Install Tesseract OCR to read scanned pages."
            ) from exc

        pages = []
        for page_number, page in enumerate(doc, start=1):
            text = ocr_page(page)
            if text:
                pages.append(f"[Page {page_number}]\n{text}")

        result = clean_extracted_text("\n\n".join(pages))
        if not result:
            raise ValueError("The PDF contains no readable text or OCR could not recognize it.")
        return result
    finally:
        doc.close()


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".csv"}:
        return clean_extracted_text(extract_txt(path))
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".docx":
        return extract_docx(path)
    raise ValueError("Supported files: PDF, DOCX, TXT, MD, CSV and audio files.")


def extract_media_text(path: Path):
    return speech_to_text(path)
