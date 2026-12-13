from pathlib import Path
from functools import lru_cache
import os
import subprocess
import wave
import io
from uuid import uuid4

AUDIO_DIR = Path(__file__).resolve().parent.parent / "uploads"
AUDIO_DIR.mkdir(exist_ok=True)

@lru_cache(maxsize=1)
def whisper_model():
    from faster_whisper import WhisperModel
    model_size = os.getenv("WHISPER_MODEL", "base")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    return WhisperModel(model_size, device=device, compute_type=compute)

def _ffmpeg():
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg is unavailable. Install imageio-ffmpeg.") from exc

def media_to_wav(path: Path) -> Path:
    out = AUDIO_DIR / f"{path.stem}_{uuid4().hex}_16k.wav"
    cmd = [_ffmpeg(), "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("Could not decode the audio. Use a valid WAV, MP3, M4A, AAC, OGG or WebM file.")
    return out

def _transcribe(wav_path: Path):
    segments, info = whisper_model().transcribe(
        str(wav_path),
        task="transcribe",
        language=None,
        vad_filter=True,
        beam_size=3,
        best_of=1,
        temperature=0,
        condition_on_previous_text=True,
    )
    text = " ".join(s.text.strip() for s in segments if s.text.strip())
    if not text:
        raise RuntimeError("No speech was detected. Please speak closer to the microphone and try again.")
    return text.strip(), info.language

def speech_to_text(path: Path):
    wav = media_to_wav(path)
    try:
        return _transcribe(wav)
    finally:
        try:
            wav.unlink(missing_ok=True)
        except Exception:
            pass

def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(pcm)
        return buf.getvalue()

def resample_pcm(pcm: bytes, src_rate: int, dst_rate: int = 16000) -> bytes:
    if src_rate == dst_rate:
        return pcm
    try:
        import audioop
        return audioop.ratecv(pcm, 2, 1, src_rate, dst_rate, None)[0]
    except ImportError:
        from audioop_lts import ratecv
        return ratecv(pcm, 2, 1, src_rate, dst_rate, None)[0]

def transcribe_pcm(pcm: bytes, sample_rate: int = 16000):
    if not pcm:
        raise RuntimeError("No microphone audio was received.")
    pcm = resample_pcm(pcm, sample_rate, 16000)
    wav_bytes = pcm_to_wav(pcm, 16000)
    tmp = AUDIO_DIR / f"live_{uuid4().hex}.wav"
    tmp.write_bytes(wav_bytes)
    try:
        return _transcribe(tmp)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass

def text_to_speech(text: str, language: str) -> Path:
    from gtts import gTTS
    if len(text) > 4500:
        raise ValueError("Voice output is limited to 4,500 characters per request. Choose text output or a shorter input.")
    lang = {"English":"en","Hindi":"hi","Telugu":"te","Tamil":"ta","Kannada":"kn","Malayalam":"ml","Bengali":"bn","Spanish":"es","French":"fr","German":"de"}.get(language, "en")
    filename = f"result_{abs(hash((text, language, os.getpid())))}.mp3"
    path = AUDIO_DIR / filename
    gTTS(text=text, lang=lang).save(path)
    return path
