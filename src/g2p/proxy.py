import argparse
import sys

from .ssml import to_ssml


def accent(text, voice="en-US", lang="kab-Latn"):
    return to_ssml(text, voice=voice, lang=lang)


def main():
    ap = argparse.ArgumentParser(description="Kabyle accent module: text -> SSML(IPA) for Gemini TTS")
    ap.add_argument("text", nargs="*", help="Kabyle text; reads stdin if omitted")
    ap.add_argument("--voice", default="en-US")
    ap.add_argument("--lang", default="kab-Latn")
    args = ap.parse_args()

    text = " ".join(args.text) if args.text else sys.stdin.read()
    print(accent(text, voice=args.voice, lang=args.lang))


if __name__ == "__main__":
    main()