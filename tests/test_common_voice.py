import io
import tarfile

import pytest

from src.train.prepare_common_voice import (
    clip_basename,
    extract_selected_clips,
    matches_gender,
    select_training_rows,
    split_for_speaker,
)
from src.train.train_tts import has_training_vram


def test_extract_selected_clips_ignores_unselected_audio(tmp_path):
    archive = tmp_path / "dataset.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, payload in (("selected.mp3", b"selected"), ("other.mp3", b"other")):
            member = tarfile.TarInfo(f"cv-corpus/kab/clips/{name}")
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))

    extracted = tmp_path / "extracted"
    extract_selected_clips(archive, extracted, ["selected.mp3"])

    assert (extracted / "selected.mp3").read_bytes() == b"selected"
    assert not (extracted / "other.mp3").exists()


def test_clip_basename_rejects_path_traversal():
    with pytest.raises(ValueError, match="Unsafe Common Voice clip path"):
        clip_basename("../outside.mp3")


def test_selection_uses_clip_duration_and_normalizes_text(tmp_path):
    tsv = tmp_path / "validated.tsv"
    tsv.write_text(
        "path\tsentence\tclient_id\n"
        "clip.wav\t  Azul   fell-ak \t speaker\n"
        "too-long.wav\tLong clip\t speaker\n",
        encoding="utf-8",
    )
    duration_tsv = tmp_path / "clip_durations.tsv"
    duration_tsv.write_text(
        "clip\tduration[ms]\nclip.wav\t2500\ntoo-long.wav\t14000\n",
        encoding="utf-8",
    )

    selected = select_training_rows(tsv, duration_tsv, None, 5)

    assert len(selected) == 1
    assert selected[0]["text"] == "Azul fell-ak"
    assert selected[0]["duration"] == 2.5


def test_female_filter_uses_only_self_declared_female_labels():
    assert matches_gender({"gender": "female_feminine"}, "female")
    assert matches_gender({"gender": "female"}, "female")
    assert not matches_gender({"gender": "male_masculine"}, "female")
    assert not matches_gender({"gender": ""}, "female")
    assert matches_gender({"gender": ""}, None)


def test_speaker_split_is_stable():
    assert split_for_speaker("hashed-speaker-id") == split_for_speaker(
        "hashed-speaker-id"
    )


def test_training_vram_guard_requires_usable_gpu():
    assert not has_training_vram(2.0)
    assert has_training_vram(8.0)
