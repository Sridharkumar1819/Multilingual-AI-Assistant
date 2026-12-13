import re
try:
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed = 0
except ImportError:
    detect_langs = None

LANGUAGE_NAMES = {
    "en":"English","hi":"Hindi","te":"Telugu","ta":"Tamil","kn":"Kannada",
    "ml":"Malayalam","bn":"Bengali","es":"Spanish","fr":"French","de":"German"
}
SCRIPT_PATTERNS = {
    "Telugu": re.compile(r"[\u0C00-\u0C7F]"),
    "Hindi": re.compile(r"[\u0900-\u097F]"),
    "Tamil": re.compile(r"[\u0B80-\u0BFF]"),
    "Kannada": re.compile(r"[\u0C80-\u0CFF]"),
    "Malayalam": re.compile(r"[\u0D00-\u0D7F]"),
    "Bengali": re.compile(r"[\u0980-\u09FF]"),
}

def normalize_text(text: str) -> str:
    if not text: return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def script_counts(text: str):
    return {lang: len(pattern.findall(text)) for lang, pattern in SCRIPT_PATTERNS.items() if pattern.search(text)}

def detect_script_language(text: str):
    scores = script_counts(text)
    return max(scores, key=scores.get) if scores else None

def detect_language(text: str) -> str:
    text = normalize_text(text)
    if len(text) < 3: return "English"
    script = detect_script_language(text)
    if script: return script
    if detect_langs is not None:
        try:
            result = detect_langs(text)
            if result: return LANGUAGE_NAMES.get(result[0].lang, "English")
        except Exception:
            pass
    # Conservative fallback for environments where langdetect is not installed.
    words = re.findall(r"[A-Za-z]+", text.lower())
    spanish = {"el", "la", "los", "las", "una", "que", "para", "con", "por", "como", "hola", "gracias", "estoy", "soy", "buenos", "dias", "del"}
    french = {"le", "les", "des", "une", "est", "dans", "pour", "avec", "que", "bonjour", "comment", "allez", "vous", "merci", "suis", "pas", "très"}
    german = {"der", "die", "das", "und", "ist", "nicht", "mit", "ein", "eine", "hallo", "guten", "tag", "danke", "bitte", "ich", "bin"}
    scores = {"Spanish": sum(w in spanish for w in words), "French": sum(w in french for w in words), "German": sum(w in german for w in words)}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "English"

def split_sentences(text: str):
    return [p.strip() for p in re.split(r"(?<=[.!?।॥！？])\s+|\n+", normalize_text(text)) if p.strip()]

def _latin_language(text: str):
    if detect_langs is not None:
        try:
            results = detect_langs(text)
            for r in results:
                if r.lang in LANGUAGE_NAMES:
                    return LANGUAGE_NAMES[r.lang]
        except Exception:
            pass
    return detect_language(text)

def detect_segment_language(segment: str) -> str:
    segment = normalize_text(segment)
    if not segment: return "English"
    script = detect_script_language(segment)
    if script: return script
    return _latin_language(segment)

def _split_script_runs(sentence: str):
    """Split Indian-script words from Latin words in the same sentence.
    This fixes the old problem where one Telugu word caused an entire English+Telugu
    sentence to be classified as Telugu."""
    tokens = re.findall(r"\S+\s*", sentence)
    groups, current, current_kind = [], [], None
    for token in tokens:
        raw = token.strip()
        counts = script_counts(raw)
        if counts:
            kind = max(counts, key=counts.get)
        elif re.search(r"[A-Za-z]", raw):
            kind = "Latin"
        else:
            kind = "Other"
        if current and kind != current_kind:
            groups.append("".join(current).strip())
            current = []
        current.append(token)
        current_kind = kind
    if current: groups.append("".join(current).strip())
    return groups

def detect_mixed_languages(text: str):
    detected = []
    for sentence in split_sentences(text):
        runs = _split_script_runs(sentence)
        # Keep normal sentences intact. Split only when more than one script kind exists.
        kinds = {"Indian" if detect_script_language(r) else "Latin" if re.search(r"[A-Za-z]", r) else "Other" for r in runs}
        if len(kinds) <= 1:
            detected.append({"text": sentence, "language": detect_segment_language(sentence)})
            continue
        for run in runs:
            if not run: continue
            detected.append({"text": run, "language": detect_segment_language(run)})
    return detected

def get_detected_language_summary(text: str) -> str:
    langs = []
    for item in detect_mixed_languages(text):
        lang = item["language"]
        if lang not in langs: langs.append(lang)
    return " + ".join(langs) if langs else "English"
