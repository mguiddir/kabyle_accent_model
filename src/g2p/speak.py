import argparse
import os
import subprocess
import sys
from pathlib import Path

from .kabyle_g2p import text_to_ipa
from .proxy import accent

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = str(ROOT / "bin" / "ffmpeg") if (ROOT / "bin" / "ffmpeg").exists() else "ffmpeg"


def _convert(src, dst):
    subprocess.run([FFMPEG, "-y", "-i", str(src), str(dst)],
                   check=True, capture_output=True)
    return dst


def say_local(text, out_wav):
    aiff = Path(out_wav).with_suffix(".aiff")
    subprocess.run(["say", "-o", str(aiff), text], check=True)
    return _convert(aiff, out_wav)


def gemini(text, out_wav, voice="Kore"):
    from .gemini_tts import synthesize
    pcm = Path(out_wav).with_suffix(".pcm")
    synthesize(text, str(pcm), voice=voice)
    return _convert(pcm, out_wav)


def main():
    ap = argparse.ArgumentParser(description="Speak a Kabyle phrase and show the accent module output")
    ap.add_argument("text", nargs="*")
    ap.add_argument("--out", default="outputs/speak.wav")
    ap.add_argument("--engine", choices=["auto", "say", "gemini"], default="auto")
    ap.add_argument("--voice", default="Kore")
    args = ap.parse_args()

    text = " ".join(args.text) if args.text else sys.stdin.read()
    if not text.strip():
        print("ERROR: no text", file=sys.stderr)
        sys.exit(1)

    ipa = text_to_ipa(text)
    ssml = accent(text)
    print("TEXT :", text)
    print("IPA  :", ipa)
    print("SSML :", ssml)

    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    engine = args.engine
    if engine == "auto":
        engine = "gemini" if has_key else "say"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if engine == "gemini":
        if not has_key:
            print("ERROR: no GEMINI_API_KEY for gemini engine", file=sys.stderr)
            sys.exit(1)
        out = gemini(text, args.out, voice=args.voice)
        note = "Gemini TTS (accent module IPA/SSML applied)"
    else:
        out = say_local(text, args.out)
        note = "local macOS 'say' (system voice - NOT a Kabyle accent; use gemini engine for the real accent)"
    print(f"WROTE: {out}  [{note}]")


if __name__ == "__main__":
    main()