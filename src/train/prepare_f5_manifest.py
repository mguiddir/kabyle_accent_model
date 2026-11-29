import argparse
import csv
import wave
from pathlib import Path, PureWindowsPath


F5_TEXT_TRANSLATION = str.maketrans(
    {";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"}
)


def load_vocab(path):
    with Path(path).open("r", encoding="utf-8") as source:
        vocab = [line.rstrip("\r\n") for line in source]
    if not vocab or vocab[0] != " ":
        raise ValueError("F5 tokenizer vocabulary must have space at index 0")
    return set(vocab)


def resolve_audio_path(value, dataset_root):
    value = (value or "").strip()
    if not value:
        raise ValueError("metadata row has an empty audio path")

    root = Path(dataset_root).resolve(strict=True)
    native_path = Path(value).expanduser()
    candidates = [native_path] if native_path.is_absolute() else [root / native_path]
    windows_name = PureWindowsPath(value).name
    if windows_name:
        candidates.append(root / "wavs" / windows_name)

    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        if not resolved.is_file():
            continue
        try:
            resolved.relative_to(root)
        except ValueError:
            if candidate == native_path and native_path.is_absolute():
                raise ValueError(f"audio path is outside the dataset root: {resolved}")
            continue
        return resolved

    raise FileNotFoundError(f"audio file not found under {root}: {value}")


def inspect_audio(path):
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        duration = audio.getnframes() / sample_rate
    if channels != 1 or sample_rate != 24000:
        raise ValueError(
            f"F5 expects 24 kHz mono audio; got {sample_rate} Hz/{channels} channels: {path}"
        )
    if not 0.3 <= duration <= 30:
        raise ValueError(f"audio duration is outside F5's 0.3-30 second range: {path}")


def build_manifest_rows(metadata_path, dataset_root, vocab_path):
    vocab = load_vocab(vocab_path)
    rows = []
    with Path(metadata_path).open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="|")
        required = {"audio", "text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("Common Voice metadata must include audio and text columns")

        for line_number, row in enumerate(reader, start=2):
            audio_path = resolve_audio_path(row.get("audio"), dataset_root)
            inspect_audio(audio_path)
            text = " ".join((row.get("text") or "").split())
            if not text:
                raise ValueError(f"metadata row {line_number} has empty text")
            missing = sorted(
                {char for char in text.translate(F5_TEXT_TRANSLATION) if char not in vocab}
            )
            if missing:
                rendered = ", ".join(repr(char) for char in missing)
                raise ValueError(
                    f"metadata row {line_number} uses characters missing from the F5 "
                    f"base vocabulary: {rendered}"
                )
            rows.append({"audio_file": str(audio_path), "text": text})

    if not rows:
        raise ValueError(f"no training rows found in {metadata_path}")
    return rows


def write_manifest(rows, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=["audio_file", "text"],
            delimiter="|",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Convert prepared Common Voice metadata to an F5-TTS manifest"
    )
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--vocab", required=True, help="F5-TTS base tokenizer vocab.txt")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = build_manifest_rows(args.metadata, args.dataset_root, args.vocab)
    write_manifest(rows, args.output)
    print(f"[f5] wrote {len(rows)} validated rows to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
