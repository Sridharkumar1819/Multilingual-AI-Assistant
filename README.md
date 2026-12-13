# Multilingual AI Assistant V3

A FastAPI web application for translating, summarizing and explaining text, documents and speech.

## Features

- Automatic source-language detection for English, Hindi, Telugu, Tamil, Kannada, Malayalam, Bengali, Spanish, French and German.
- Text input and PDF, DOCX, TXT, Markdown, CSV document upload.
- Uploaded audio transcription and browser microphone recording.
- Translation, summarization and structured explanation.
- Text, generated speech (gTTS; internet required) and downloadable DOCX output.
- Mixed-script handling for common English + Indian-language input.

## Requirements

- Python 3.11 is recommended for the broadest compatibility of the speech and ML dependencies.
- Install the packages in `requirements.txt`. PyTorch installation may need a platform-specific build; use the official PyTorch installer if the default pip install does not match your CPU/GPU.
- FFmpeg is supplied through `imageio-ffmpeg` for supported audio decoding.
- Scanned PDF OCR requires the Tesseract executable and the relevant language data files. OCR is optional; text-based PDFs do not require it.
- AI models are downloaded from Hugging Face on the first request that needs each model. This requires internet access and sufficient disk/RAM/VRAM.

## Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. For microphone access, use localhost/127.0.0.1 in a modern browser and allow microphone permission.

## Configuration

Edit `.env` to select model IDs and speech settings. Defaults are:

- Translation: `facebook/nllb-200-distilled-600M`
- Summarization: `csebuetnlp/mT5_multilingual_XLSum`
- Explanation: `google/flan-t5-base` (input is normalized to English before explanation)
- Speech recognition: `base` Whisper model on CPU with int8 compute

The first model call can take several minutes. The models are cached in memory after loading. CPU inference can be slow, especially for long documents.

## Upload limits and formats

- Maximum uploaded file size: 20 MB.
- Maximum live recording payload: 30 MB.
- Documents: PDF, DOCX, TXT, MD, CSV.
- Audio: WAV, MP3, M4A, AAC, OGG, WebM.

## Run checks

```powershell
python -m compileall -q app
```

The repository includes no automated model-quality benchmark. Translation, summary and explanation quality depends on the selected Hugging Face model, input language, document quality and available compute.
