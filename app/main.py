from pathlib import Path
import json
import os
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.services.extractor import extract_text, AUDIO_EXTENSIONS
from app.services.nlp_service import process_text
from app.services.speech import text_to_speech, speech_to_text, transcribe_pcm
from app.services.document import create_result_docx
from app.services.language import detect_language, get_detected_language_summary

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", *AUDIO_EXTENSIONS}

app = FastAPI(title="Multilingual AI Assistant")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

# Heavy Whisper/NLP work must not block FastAPI's event loop.
executor = ThreadPoolExecutor(max_workers=max(1, int(os.getenv("AI_WORKERS", "1"))))


def save_upload(file: UploadFile) -> Path:
    safe_name = Path(file.filename or "upload.bin").name
    return UPLOAD_DIR / f"{uuid4().hex}_{safe_name}"


def process_pipeline(text: str, operation: str, target_language: str, output_type: str):
    detected_language = detect_language(text)
    result = process_text(text, operation, detected_language, target_language)
    audio_url = None
    document_url = None

    if output_type == "voice":
        audio_path = text_to_speech(result, target_language)
        audio_url = f"/api/audio/{audio_path.name}"
    elif output_type == "document":
        doc_path = create_result_docx(result, operation, target_language, get_detected_language_summary(text))
        document_url = f"/api/document/{doc_path.name}"

    return {
        "input_text": text,
        "detected_language": get_detected_language_summary(text),
        "result": result,
        "audio_url": audio_url,
        "document_url": document_url,
    }


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/process")
async def process(
    operation: str = Form(...),
    input_type: str = Form(...),
    input_text: str = Form(""),
    target_language: str = Form("English"),
    output_type: str = Form("text"),
    file: UploadFile | None = File(None),
):
    try:
        text = input_text.strip()
        if input_type not in {"text", "document", "live_voice"}:
            return JSONResponse({"error": "Invalid input type."}, status_code=400)

        if input_type == "document":
            if not file:
                return JSONResponse({"error": "Please upload a document or audio file."}, status_code=400)

            original_name = Path(file.filename or "").name
            ext = Path(original_name).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                return JSONResponse({"error": "Unsupported file type. Upload PDF, DOCX, TXT, MD, CSV or a supported audio file."}, status_code=400)

            content = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                return JSONResponse({"error": "File is too large. Maximum upload size is 20 MB."}, status_code=413)

            path = save_upload(file)
            path.write_bytes(content)
            try:
                # Audio transcription returns (transcript, Whisper language); only the
                # transcript should enter the NLP pipeline.
                if ext in AUDIO_EXTENSIONS:
                    text, _whisper_language = await _run_thread(speech_to_text, path)
                else:
                    text = await _run_thread(extract_text, path)
            finally:
                path.unlink(missing_ok=True)

        elif input_type == "live_voice":
            # The live-voice WebSocket performs the actual recording/transcription.
            if not text:
                return JSONResponse({"error": "Record your live voice first."}, status_code=400)

        if not text or not isinstance(text, str) or not text.strip():
            return JSONResponse({"error": "No usable text was found. Check the input or uploaded file."}, status_code=400)
        if operation not in {"translate", "summarize", "explain"}:
            return JSONResponse({"error": "Invalid operation. Choose translate, summarize or explain."}, status_code=400)
        if target_language not in {"English", "Hindi", "Telugu", "Tamil", "Kannada", "Malayalam", "Bengali", "Spanish", "French", "German"}:
            return JSONResponse({"error": "Unsupported target language."}, status_code=400)
        if output_type not in {"text", "voice", "document"}:
            return JSONResponse({"error": "Invalid output format."}, status_code=400)

        return await _run_thread(process_pipeline, text, operation, target_language, output_type)

    except Exception as exc:
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


async def _run_thread(func, *args):
    import asyncio
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, lambda: func(*args))


@app.get("/api/audio/{filename}")
async def get_audio(filename: str):
    path = UPLOAD_DIR / Path(filename).name
    if not path.exists():
        return JSONResponse({"error": "Audio not found."}, status_code=404)
    return FileResponse(path, media_type="audio/mpeg", filename=path.name)


@app.get("/api/document/{filename}")
async def get_document(filename: str):
    path = UPLOAD_DIR / Path(filename).name
    if not path.exists():
        return JSONResponse({"error": "Document not found."}, status_code=404)
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=path.name,
    )


@app.websocket("/ws/live-voice")
async def live_voice(websocket: WebSocket):
    await websocket.accept()
    pcm = bytearray()
    sample_rate = 16000
    operation = "translate"
    target_language = "English"
    output_type = "text"
    started = False

    try:
        await websocket.send_json({"type": "connected"})

        while True:
            message = await websocket.receive()

            if message.get("text"):
                data = json.loads(message["text"])
                action = data.get("action")

                if action == "start":
                    pcm.clear()
                    sample_rate = int(data.get("sample_rate", 16000))
                    if not 8000 <= sample_rate <= 96000:
                        await websocket.send_json({"type": "error", "message": "Unsupported microphone sample rate."})
                        continue
                    operation = data.get("operation", "translate")
                    target_language = data.get("target_language", "English")
                    output_type = data.get("output_type", "text")
                    if operation not in {"translate", "summarize", "explain"} or target_language not in {"English", "Hindi", "Telugu", "Tamil", "Kannada", "Malayalam", "Bengali", "Spanish", "French", "German"} or output_type not in {"text", "voice", "document"}:
                        await websocket.send_json({"type": "error", "message": "Invalid voice-processing settings."})
                        continue
                    started = True
                    await websocket.send_json({
                        "type": "recording_started",
                        "message": "Microphone is active. Speak clearly.",
                    })

                elif action == "stop":
                    if not started:
                        await websocket.send_json({"type": "error", "message": "Voice session was not started."})
                        continue

                    if not pcm:
                        await websocket.send_json({"type": "error", "message": "No microphone audio was received."})
                        continue

                    await websocket.send_json({
                        "type": "processing",
                        "message": "Voice captured. Transcribing and processing...",
                    })

                    # Run Whisper and the NLP pipeline outside the WebSocket event loop.
                    text, whisper_language = await _run_thread(transcribe_pcm, bytes(pcm), sample_rate)
                    result = await _run_thread(process_pipeline, text, operation, target_language, output_type)

                    await websocket.send_json({
                        "type": "completed",
                        "whisper_language": whisper_language,
                        **result,
                    })
                    break

            elif message.get("bytes") and started:
                if len(pcm) + len(message["bytes"]) > 30 * 1024 * 1024:
                    await websocket.send_json({"type": "error", "message": "Recording is too long. Please keep recordings under the 30 MB limit."})
                    break
                pcm.extend(message["bytes"])

                # Only acknowledge received audio. Do NOT repeatedly run Whisper on the
                # entire growing recording; that was the major live-voice performance problem.
                if len(pcm) % (sample_rate * 2) < 4096:
                    await websocket.send_json({
                        "type": "audio_received",
                        "seconds": round(len(pcm) / max(1, sample_rate * 2), 1),
                    })

    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
