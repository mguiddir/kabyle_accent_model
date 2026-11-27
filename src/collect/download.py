import argparse
import json
import subprocess
from pathlib import Path

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_one(url, out_dir, sr, ch, ffmpeg=None, player_client=None):
    out_tmpl = str(Path(out_dir) / "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        url,
        "-x",
        "--audio-format", "wav",
        "--postprocessor-args", f"-ar {sr} -ac {ch}",
        "-o", out_tmpl,
        "--no-warnings",
        "--no-playlist",
    ]
    if ffmpeg:
        cmd += ["--ffmpeg-location", ffmpeg]
    if player_client:
        cmd += ["--extractor-args", f"youtube:player_client={player_client}"]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifest = Path(cfg["paths"]["manifest"])
    audio_dir = Path(cfg["paths"]["audio_dir"])
    audio_dir.mkdir(parents=True, exist_ok=True)

    a = cfg["audio"]
    ffmpeg = cfg.get("ffmpeg")
    player_client = cfg.get("youtube_player_client")
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    done = 0
    for row in rows:
        vid = row["id"]
        target = audio_dir / f"{vid}.wav"
        if target.exists():
            continue
        print(f"[download] {vid} {row.get('title')}")
        try:
            download_one(row["url"], audio_dir, a["sample_rate"], a["channels"],
                         ffmpeg=ffmpeg, player_client=player_client)
            done += 1
        except subprocess.CalledProcessError as e:
            print(f"[download] FAILED {vid}: {e}")

    print(f"[download] downloaded {done} new files -> {audio_dir}")


if __name__ == "__main__":
    main()