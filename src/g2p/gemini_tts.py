import argparse
import os
import sys
from pathlib import Path

from .proxy import accent


def synthesize(text, out_path, voice="Kore", model="gemini-2.5-flash-preview-tts", plain=False):
    from google import genai
    from google.genai import types

    payload = text if plain else accent(text)
    client = genai.Client()
    response = client.models.generate_content(
        model=model,
        contents=[types.Content(parts=[types.Part(text=payload)])],
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    part = response.candidates[0].content.parts[0]
    audio = part.inline_data.data
    Path(out_path).write_bytes(audio)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Synthesize Kabyle via Gemini TTS through the accent module")
    ap.add_argument("text", nargs="*")
    ap.add_argument("--out", default="outputs/out.pcm")
    ap.add_argument("--voice", default="Kore")
    ap.add_argument("--model", default="gemini-2.5-flash-preview-tts")
    ap.add_argument("--plain", action="store_true", help="send raw text (no IPA/SSML) for A/B comparison")
    args = ap.parse_args()

    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        print("ERROR: set GEMINI_API_KEY in your environment (do not hardcode it).", file=sys.stderr)
        sys.exit(1)

    text = " ".join(args.text) if args.text else sys.stdin.read()
    try:
        out = synthesize(text, args.out, voice=args.voice, model=args.model, plain=args.plain)
    except ImportError:
        print("ERROR: pip install google-genai", file=sys.stderr)
        sys.exit(1)
    print(f"[gemini_tts] wrote {out} (raw PCM 24k mono; convert: "
          f"ffmpeg -f s16le -ar 24000 -ac 1 -i {out} out.wav)")


if __name__ == "__main__":
    main()