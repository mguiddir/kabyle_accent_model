import argparse
import json
import shutil
import tempfile
from pathlib import Path

import yaml

from src.collect.lyrics import fetch_subtitles, clean
from src.learn.aggregate import aggregate, write_lexicon
from src.learn.teacher import to_ipa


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


def get_lyrics(song, cfg, work_dir):
    if song.get("lyrics"):
        return clean(song["lyrics"])
    return clean(fetch_subtitles(
        song["url"],
        work_dir,
        player_client=cfg.get("youtube_player_client"),
        langs="kab",
    ))


def validate_backend(backend):
    if backend == "rules":
        raise ValueError(
            "the rules backend only repeats the existing G2P rules and cannot "
            "learn; choose 'ollama' or 'gemini' to create a learned lexicon"
        )
    if backend not in {"ollama", "gemini"}:
        raise ValueError(f"unsupported learning backend: {backend}")


def main():
    ap = argparse.ArgumentParser(description="Learn Kabyle pronunciation from a song list")
    ap.add_argument("--songs", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    lc = cfg["learn"]
    backend = lc.get("backend", "rules")
    validate_backend(backend)
    tmp_dir = Path(lc.get("temp_dir", "data/learn/tmp"))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    songs = load_songs(args.songs)
    if args.limit:
        songs = songs[: args.limit]

    print(f"[learn] backend={backend} songs={len(songs)}")
    all_pairs = []
    used = 0

    for i, song in enumerate(songs, 1):
        url = song.get("url")
        print(f"[learn] ({i}/{len(songs)}) {url}", flush=True)
        work = Path(tempfile.mkdtemp(dir=tmp_dir))
        try:
            lyrics = get_lyrics(song, cfg, work)
            if not lyrics:
                print("[learn] no Kabyle lyrics or subtitles, skip", flush=True)
                continue
            pairs = to_ipa(lyrics, cfg)
            all_pairs.extend((p["word"], p["ipa"]) for p in pairs if p.get("word") and p.get("ipa"))
            used += 1
            print(f"[learn] {len(pairs)} word->ipa pairs", flush=True)
        except Exception as e:
            print(f"[learn] FAILED for {url}: {e}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    lexicon, votes = aggregate(all_pairs)
    out = write_lexicon(lexicon, votes, Path(lc.get("lexicon_out", "data/learn/learned_lexicon.tsv")))
    print(f"[learn] songs used: {used}, unique words: {len(lexicon)} -> {out}")
    print("[learn] temp audio deleted; offline G2P now loads this lexicon automatically.")


if __name__ == "__main__":
    main()