from src.learn.aggregate import aggregate, write_lexicon
from src.collect.lyrics import parse_vtt_segments
from src.learn.ingest import get_lyrics, validate_backend
from src.train.prepare_dataset import timed_audio_segments, validate_segment


def test_aggregate_majority_vote():
    pairs = [("azul", "azul"), ("azul", "azul"), ("azul", "azyl"), ("fell", "fəll")]
    lexicon, votes = aggregate(pairs)
    assert lexicon["azul"] == "azul"
    assert votes["azul"]["azul"] == 2
    assert lexicon["fell"] == "fəll"


def test_write_lexicon(tmp_path):
    lexicon, votes = aggregate([("kab", "kab"), ("kab", "kab")])
    out = write_lexicon(lexicon, votes, tmp_path / "lex.tsv")
    body = open(out, encoding="utf-8").read()
    assert "kab\tkab\t2\t2" in body


def test_parse_vtt_segments_preserves_timing_and_decodes_text():
    vtt = """WEBVTT

00:00:01.200 --> 00:00:02.500
<c>Azul &amp; fell-iw</c>

00:00:02.500 --> 00:00:04.000
Tanemmirt
"""
    assert parse_vtt_segments(vtt) == [
        {"start": 1.2, "end": 2.5, "text": "Azul & fell-iw"},
        {"start": 2.5, "end": 4.0, "text": "Tanemmirt"},
    ]


def test_validate_segment_rejects_out_of_range_times():
    try:
        validate_segment({"start": 2, "end": 5, "text": "Azul"}, duration=4)
    except ValueError as exc:
        assert "invalid segment bounds" in str(exc)
    else:
        raise AssertionError("out-of-range segment should be rejected")


def test_validate_segment_normalizes_whitespace():
    assert validate_segment(
        {"start": 1, "end": 2, "text": "  Azul \n fell-iw "},
        duration=3,
    ) == (1, 2, "Azul fell-iw")


def test_timed_audio_segments_uses_caption_boundaries():
    import numpy as np

    audio = np.arange(1000, dtype=np.int16)
    segments = timed_audio_segments(
        audio,
        1000,
        [{"start": 0.2, "end": 0.5, "text": "Azul"}],
    )
    clip, text = segments[0]
    assert clip.tolist() == list(range(200, 500))
    assert text == "Azul"


def test_learning_requires_a_real_teacher_backend():
    try:
        validate_backend("rules")
    except ValueError as exc:
        assert "cannot learn" in str(exc)
    else:
        raise AssertionError("rules cannot create new pronunciation knowledge")


def test_lexicon_learning_requests_only_kabyle_subtitles(monkeypatch, tmp_path):
    from src.learn import ingest

    calls = {}

    def fake_fetch(url, work_dir, player_client=None, langs=None):
        calls["langs"] = langs
        return "Azul"

    monkeypatch.setattr(ingest, "fetch_subtitles", fake_fetch)
    assert get_lyrics({"url": "https://example.org/audio"}, {}, tmp_path) == "Azul"
    assert calls["langs"] == "kab"


def test_lexicon_learning_uses_explicit_text_without_subtitle_fetch(monkeypatch, tmp_path):
    from src.learn import ingest

    def fail_fetch(*args, **kwargs):
        raise AssertionError("provided lyrics should not fetch captions")

    monkeypatch.setattr(ingest, "fetch_subtitles", fail_fetch)
    assert get_lyrics({"lyrics": "  Azul \n fell-iw "}, {}, tmp_path) == "Azul \n fell-iw"