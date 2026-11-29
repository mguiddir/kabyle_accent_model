import argparse
from pathlib import Path


def synthesize(text, speaker_wav, out_path, language="en"):
    try:
        import torch
        from TTS.api import TTS
    except ImportError as exc:
        raise RuntimeError(
            "XTTS dependencies are missing. Install with "
            "pip install -r requirements-train.txt"
        ) from exc

    speaker = Path(speaker_wav).resolve()
    if not speaker.is_file():
        raise FileNotFoundError(f"Voice sample not found: {speaker}")

    output = Path(out_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    tts.tts_to_file(
        text=text,
        speaker_wav=str(speaker),
        language=language,
        file_path=str(output),
    )
    return str(output)


def main():
    parser = argparse.ArgumentParser(
        description="Clone a reference voice with Coqui XTTS v2"
    )
    parser.add_argument("text", nargs="+")
    parser.add_argument(
        "--speaker",
        default="data/train/user_voice_sample/example_16k.wav",
    )
    parser.add_argument("--out", default="outputs/user_voice.wav")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    text = " ".join(args.text)
    try:
        output = synthesize(text, args.speaker, args.out, args.language)
    except (ImportError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"WROTE: {output}")


if __name__ == "__main__":
    main()
