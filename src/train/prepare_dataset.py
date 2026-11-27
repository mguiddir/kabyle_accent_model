import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import yaml

from src.collect.download import download_one
from src.collect.lyrics import fetch_subtitle_segments
from src.preprocess.audio import read_wav, write_wav

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_songs(path):
    songs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        songs.append(json.loads(line) if line.startswith("{") else {"url": line})
    return songs


def song_segments(song, cfg, work):
    segments = song.get("segments")
    if segments is not None:
        if not isinstance(segments, list):
            raise ValueError("'segments' must be a list of timed text segments")
        return segments
    return fetch_subtitle_segments(
        song["url"],
        work,
        player_client=cfg.get("youtube_player_client"),
        langs="kab",
    )


def validate_segment(segment, duration):
    if not isinstance(segment, dict):
        raise ValueError("each segment must be an object with start, end, and text")
    try:
        start = float(segment["start"])
        end = float(segment["end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("each segment needs numeric start and end times") from exc
    text = segment.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("each segment needs non-empty text")
    if start < 0 or end <= start or end > duration:
        raise ValueError(
            f"invalid segment bounds {start:.3f}-{end:.3f}s for "
            f"{duration:.3f}s audio"
        )
    return start, end, " ".join(text.split())


def timed_audio_segments(data, sr, segments):
    duration = len(data) / sr
    aligned = []
    for segment in segments:
        start, end, text = validate_segment(segment, duration)
        first = max(0, int(start * sr))
        last = min(len(data), int(end * sr))
        if last <= first:
            raise ValueError("segment is shorter than one audio sample")
        aligned.append((data[first:last], text))
    return aligned


def main():
    ap = argparse.ArgumentParser(description="Build a TTS-ready parallel corpus from a song list")
    ap.add_argument("--songs", default="data/songs.jsonl")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="data/train/metadata.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    audio_cfg = cfg["audio"]
    out_path = Path(args.out)
    wav_dir = out_path.parent / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(cfg["learn"].get("temp_dir", "data/learn/tmp"))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    songs = load_songs(args.songs)
    if args.limit:
        songs = songs[: args.limit]

    rows = []
    for i, song in enumerate(songs, 1):
        url = song.get("url")
        print(f"[dataset] ({i}/{len(songs)}) {url}", flush=True)
        work = Path(tempfile.mkdtemp(dir=tmp_dir))
        try:
            download_one(url, work, audio_cfg["sample_rate"], audio_cfg["channels"],
                         ffmpeg=cfg.get("ffmpeg"), player_client=cfg.get("youtube_player_client"))
            wavs = list(work.glob("*.wav"))
            if not wavs:
                print("[dataset] no audio, skip", flush=True)
                continue
            segments = song_segments(song, cfg, work)
            data, sr = read_wav(wavs[0])
            if not segments:
                print(
                    "[dataset] no timestamped Kabyle text; plain lyrics are "
                    "not assigned to guessed audio ranges",
                    flush=True,
                )
                continue
            aligned = timed_audio_segments(data, sr, segments)
            for k, (clip, text) in enumerate(aligned):
                name = f"{wavs[0].stem}_{k:03d}.wav"
                write_wav(wav_dir / name, clip, sr)
                rows.append({
                    "audio": str(wav_dir / name),
                    "text": text,
                    "duration": round(len(clip) / sr, 2),
                })
            print(f"[dataset] {len(segments)} timestamped text/audio pairs", flush=True)
        except Exception as e:
            print(f"[dataset] FAILED: {str(e)[:80]}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "text", "duration"], delimiter="|")
        w.writeheader()
        w.writerows(rows)
    print(f"[dataset] {len(rows)} aligned clips -> {out_path}")
    if not rows:
        print(
            "[dataset] no training data written; provide Kabyle timed segments "
            "or videos with Kabyle subtitles."
        )


if __name__ == "__main__":
    main()