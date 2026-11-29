import csv
import wave

import pytest

from src.train.prepare_f5_manifest import build_manifest_rows, write_manifest


def write_test_audio(path, sample_rate=24000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\x00\x00" * sample_rate)


def write_metadata(path, audio_path, text="Taqbaylit ɛɣ"):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=["audio", "text", "duration"],
            delimiter="|",
        )
        writer.writeheader()
        writer.writerow({"audio": audio_path, "text": text, "duration": "1.0"})


def write_vocab(path, characters):
    path.write_text(" \n" + "\n".join(characters) + "\n", encoding="utf-8")


def test_manifest_resolves_moved_windows_audio_path_and_preserves_kabyle(tmp_path):
    root = tmp_path / "dataset"
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True)
    audio_path = wav_dir / "clip.wav"
    write_test_audio(audio_path)

    metadata = root / "metadata_train.csv"
    write_metadata(metadata, r"D:\old\checkout\wavs\clip.wav")
    vocab = tmp_path / "vocab.txt"
    write_vocab(vocab, list("Taqbaylit") + ["ɛ", "ɣ"])

    rows = build_manifest_rows(metadata, root, vocab)
    output = tmp_path / "f5.csv"
    write_manifest(rows, output)

    with output.open("r", encoding="utf-8", newline="") as source:
        result = list(csv.DictReader(source, delimiter="|"))
    assert len(result) == 1
    assert result[0]["audio_file"] == str(audio_path.resolve())
    assert result[0]["text"] == "Taqbaylit ɛɣ"


def test_manifest_fails_explicitly_for_uncovered_text_character(tmp_path):
    root = tmp_path / "dataset"
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True)
    write_test_audio(wav_dir / "clip.wav")
    metadata = root / "metadata_train.csv"
    write_metadata(metadata, "wavs/clip.wav", text="Taqbaylit ɣ")
    vocab = tmp_path / "vocab.txt"
    write_vocab(vocab, list("Taqbaylit"))

    with pytest.raises(ValueError, match="missing from the F5 base vocabulary"):
        build_manifest_rows(metadata, root, vocab)


def test_manifest_rejects_audio_with_wrong_sample_rate(tmp_path):
    root = tmp_path / "dataset"
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True)
    write_test_audio(wav_dir / "clip.wav", sample_rate=16000)
    metadata = root / "metadata_train.csv"
    write_metadata(metadata, "wavs/clip.wav")
    vocab = tmp_path / "vocab.txt"
    write_vocab(vocab, list("Taqbaylit") + ["ɛ", "ɣ"])

    with pytest.raises(ValueError, match="24 kHz mono"):
        build_manifest_rows(metadata, root, vocab)
