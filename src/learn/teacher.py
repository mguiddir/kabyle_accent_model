import json
import re

import requests

from src.g2p.kabyle_g2p import word_to_ipa

WORD_RE = re.compile(r"[A-Za-zÀ-ÿḍḤṭẓɣ]+")
JSON_RE = re.compile(r"\[.*\]", re.S)

IPA_PROMPT = (
    "Convert the following Kabyle (Taqbaylit, Berber Latin script) lyrics into IPA. "
    'Return ONLY a JSON array where each element is {"word": <original word>, '
    '"ipa": <ipa transcription>}. Preserve order. No commentary.\n\nText:\n'
)


def _parse_pairs(raw):
    m = JSON_RE.search(raw or "")
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return []


def _rules_to_ipa(text):
    return [{"word": w, "ipa": word_to_ipa(w.lower())} for w in WORD_RE.findall(text)]


def _ollama_generate(host, model, prompt):
    r = requests.post(f"{host}/api/generate",
                      json={"model": model, "prompt": prompt, "stream": False}, timeout=300)
    r.raise_for_status()
    return r.json().get("response", "")


def _whisper_transcribe(audio_path, model_size):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), language="ar", vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def transcribe(audio_path, cfg):
    lc = cfg["learn"]
    backend = lc.get("backend", "rules")
    if backend == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client()
        data = open(audio_path, "rb").read()
        part = types.Part.from_bytes(data=data, mime_type="audio/wav")
        prompt = ("Transcribe this Kabyle song verbatim in Kabyle Latin script "
                  "(Taqbaylit). Output only the transcript text, no commentary.")
        resp = client.models.generate_content(
            model=lc.get("teacher_model", "gemini-flash-latest"),
            contents=[types.Content(parts=[part, types.Part(text=prompt)])])
        return (resp.text or "").strip()
    return _whisper_transcribe(audio_path, lc.get("whisper_model", "small"))


def to_ipa(text, cfg):
    lc = cfg["learn"]
    backend = lc.get("backend", "rules")
    if backend == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client()
        resp = client.models.generate_content(
            model=lc.get("teacher_model", "gemini-flash-latest"),
            contents=[types.Content(parts=[types.Part(text=IPA_PROMPT + text)])])
        return _parse_pairs(resp.text)
    if backend == "ollama":
        raw = _ollama_generate(lc.get("ollama_host", "http://localhost:11434"),
                               lc.get("ollama_model", "llama3.1"), IPA_PROMPT + text)
        return _parse_pairs(raw)
    return _rules_to_ipa(text)