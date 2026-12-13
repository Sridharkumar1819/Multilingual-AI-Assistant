import os
import re
from functools import lru_cache
from typing import List

import torch

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from app.services.language import detect_mixed_languages

TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "csebuetnlp/mT5_multilingual_XLSum")
EXPLANATION_MODEL = os.getenv("EXPLANATION_MODEL", "google/flan-t5-base")

LANG_CODES = {
    "English": "eng_Latn", "Hindi": "hin_Deva", "Telugu": "tel_Telu",
    "Tamil": "tam_Taml", "Kannada": "kan_Knda", "Malayalam": "mal_Mlym",
    "Bengali": "ben_Beng", "Spanish": "spa_Latn", "French": "fra_Latn",
    "German": "deu_Latn",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

@lru_cache(maxsize=1)
def _transformers():
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        return AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("AI model dependencies are missing. Install requirements.txt (especially transformers).") from exc

@lru_cache(maxsize=1)
def translation_model():
    AutoModelForSeq2SeqLM, AutoTokenizer = _transformers()
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATION_MODEL, torch_dtype=DTYPE).to(DEVICE)
    model.eval()
    return tokenizer, model

@lru_cache(maxsize=1)
def summary_model():
    AutoModelForSeq2SeqLM, AutoTokenizer = _transformers()
    tokenizer = AutoTokenizer.from_pretrained(SUMMARY_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(SUMMARY_MODEL, torch_dtype=DTYPE).to(DEVICE)
    model.eval()
    return tokenizer, model

@lru_cache(maxsize=1)
def explanation_model():
    AutoModelForSeq2SeqLM, AutoTokenizer = _transformers()
    tokenizer = AutoTokenizer.from_pretrained(EXPLANATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(EXPLANATION_MODEL, torch_dtype=DTYPE).to(DEVICE)
    model.eval()
    return tokenizer, model

def clean(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def chunks(text: str, words: int = 180) -> List[str]:
    text = clean(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?।॥！？])\s+", text)
    result, current, count = [], [], 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        n = len(sentence.split())
        if current and count + n > words:
            result.append(" ".join(current))
            current, count = [], 0
        if n > words:
            words_list = sentence.split()
            for i in range(0, len(words_list), words):
                part = " ".join(words_list[i:i + words])
                if len(part.split()) >= words:
                    result.append(part)
                else:
                    current.append(part)
                    count += len(part.split())
        else:
            current.append(sentence)
            count += n
    if current:
        result.append(" ".join(current))
    return result

def generate(tokenizer, model, prompt: str, max_input_tokens=768, max_new_tokens=300, beams=4):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=beams,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
            early_stopping=True,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()

def is_protected_content(text: str) -> bool:
    patterns = [
        r"\bdef\s+\w+\s*\(", r"\bclass\s+\w+", r"\bimport\s+\w+",
        r"\bfrom\s+\w+\s+import\s+", r"\bSELECT\b.+\bFROM\b",
        r"\bfunction\s+\w+\s*\(", r"=>", r"</?[a-zA-Z][^>]*>",
    ]
    return any(re.search(p, text, re.I) for p in patterns) or (
        len(re.findall(r"\d", text)) >= 2 and re.search(r"[=+\-*/^²³√∑∫<>]", text) is not None
    )

def translate_segment(text: str, source: str, target: str) -> str:
    text = clean(text)
    if not text or source == target:
        return text
    src, tgt = LANG_CODES.get(source), LANG_CODES.get(target)
    if not src or not tgt:
        raise ValueError(f"Unsupported translation language: {source} -> {target}")
    tokenizer, model = translation_model()
    tokenizer.src_lang = src
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}
    forced_bos = tokenizer.convert_tokens_to_ids(tgt)
    with torch.inference_mode():
        generated = model.generate(
            **encoded, forced_bos_token_id=forced_bos,
            max_new_tokens=500, num_beams=4,
            no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()

def translate_long(text: str, source: str, target: str) -> str:
    text = clean(text)
    if not text or source == target:
        return text
    parts = chunks(text, 180)
    return clean("\n\n".join(translate_segment(p, source, target) for p in parts if p.strip()))

def translate(text: str, source: str, target: str) -> str:
    text = clean(text)
    if not text or source == target:
        return text
    translated_parts = []
    for segment in detect_mixed_languages(text):
        segment_text = segment["text"]
        detected_source = segment["language"]
        if not segment_text.strip():
            continue
        if is_protected_content(segment_text):
            translated_parts.append(segment_text)
            continue
        if detected_source not in LANG_CODES:
            detected_source = source
        try:
            translated_parts.append(translate_segment(segment_text, detected_source, target))
        except Exception:
            translated_parts.append(translate_segment(segment_text, source, target))
    return clean("\n\n".join(translated_parts))

def _summary_budget(word_count: int):
    # Deliberately more generous than the old V3 budget.
    if word_count <= 80:
        return max(50, int(word_count * 0.75)), 130
    if word_count <= 250:
        return max(100, int(word_count * 0.55)), 180
    if word_count <= 600:
        return max(180, int(word_count * 0.40)), 250
    if word_count <= 1500:
        return max(300, int(word_count * 0.30)), 320
    if word_count <= 4000:
        return max(500, int(word_count * 0.24)), 360
    return max(700, int(word_count * 0.20)), 400

def _normalize_to_english(text: str, source: str) -> str:
    parts = []
    for segment in detect_mixed_languages(text):
        s = segment["text"]
        lang = segment["language"]
        if not s.strip():
            continue
        if is_protected_content(s) or lang == "English":
            parts.append(s)
        else:
            try:
                parts.append(translate_segment(s, lang if lang in LANG_CODES else source, "English"))
            except Exception:
                parts.append(s)
    return clean("\n".join(parts))

def summarize(text: str, source: str, target: str) -> str:
    text = clean(text)
    if not text:
        return ""
    if len(text.split()) <= 45:
        return translate(text, source, target) if source != target else text

    normalized = _normalize_to_english(text, source)
    input_words = len(normalized.split())
    target_words, per_chunk = _summary_budget(input_words)
    tokenizer, model = summary_model()

    source_chunks = chunks(normalized, 180)
    partials = []
    for chunk in source_chunks:
        prompt = (
            "Create a detailed, faithful summary of this content. "
            "Retain the main topic, important facts, names, dates, numbers, "
            "definitions, steps, causes, effects, examples and conclusions. "
            "Write enough detail for a reader to understand the original without reading it. "
            "Do not add information.\n\nCONTENT:\n" + chunk
        )
        result = generate(tokenizer, model, prompt, 512, per_chunk, 4)
        if result:
            partials.append(result)

    if not partials:
        result = normalized
    elif len(partials) == 1:
        result = partials[0]
    else:
        combined = "\n\n".join(partials)
        # A second synthesis keeps details from many chunks while producing one coherent answer.
        result = generate(
            tokenizer, model,
            "Combine these detailed section summaries into one comprehensive and faithful summary. "
            "Preserve important facts, names, numbers, dates, definitions, steps, causes, effects, "
            "examples and conclusions. Do not mention that section summaries were used.\n\n" + combined,
            1024, max(220, min(650, target_words)), 4
        ) or combined

    result = clean(result)
    if target != "English":
        result = translate_long(result, "English", target)
    return clean(result)

def _explain_chunk(text: str, tokenizer, model) -> str:
    prompt = (
        "Give a comprehensive explanation of the following content. "
        "First state what the content is about. Then cover the important details, "
        "definitions, concepts, facts, steps, components, relationships, causes and effects, "
        "examples, numbers, dates and conclusions when they are present. "
        "Do not omit important information from the supplied content and do not invent facts. "
        "Use clear structured prose.\n\nCONTENT:\n" + text
    )
    return generate(tokenizer, model, prompt, 768, 420, 4)

def explain(text: str, source: str, target: str) -> str:
    text = clean(text)
    if not text:
        return ""
    english = _normalize_to_english(text, source)
    tokenizer, model = explanation_model()
    input_words = len(english.split())

    if input_words <= 500:
        result = _explain_chunk(english, tokenizer, model)
    else:
        # Hierarchical explanation for large documents instead of one truncated prompt.
        partials = []
        for part in chunks(english, 180):
            explanation = _explain_chunk(part, tokenizer, model)
            if explanation:
                partials.append(explanation)
        combined = "\n\n".join(partials)
        result = generate(
            tokenizer, model,
            "Create a comprehensive final explanation from the following detailed explanations. "
            "Cover the full input: what it is about, important details, concepts, facts, "
            "steps, relationships, causes/effects, examples, numbers, dates and conclusions. "
            "Do not lose important details and do not invent information. Organize the answer "
            "with clear paragraphs and headings where useful.\n\n" + combined,
            1024, 850, 4
        ) or combined

    result = clean(result)
    if target != "English":
        result = translate_long(result, "English", target)
    return clean(result)

def process_text(text: str, operation: str, source_language: str, target_language: str) -> str:
    text = clean(text)
    if not text:
        raise ValueError("Input text is empty.")
    if len(text) > 250000:
        raise ValueError("Input is too large. Please use a smaller document.")
    operation = operation.lower().strip()
    if operation == "translate":
        return translate(text, source_language, target_language)
    if operation == "summarize":
        return summarize(text, source_language, target_language)
    if operation == "explain":
        return explain(text, source_language, target_language)
    raise ValueError("Invalid operation. Use translate, summarize, or explain.")
