import argparse
import html
import json
import re
import subprocess
from pathlib import Path

import requests
import yaml
from bs4 import BeautifulSoup


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_description(url, player_client=None):
    cmd = ["yt-dlp", url, "--dump-json", "--no-warnings", "--skip-download"]
    if player_client:
        cmd += ["--extractor-args", f"youtube:player_client={player_client}"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    meta = json.loads(out)
    return meta.get("description") or ""


def looks_like_lyrics(text):
    if not text:
        return False
    lines = [l for l in text.splitlines() if l.strip()]
    return len(lines) >= 8 and len(text) > 300


def clean_vtt(raw):
    out = []
    for line in raw.splitlines():
        if "-->" in line or line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:"):
            continue
        line = re.sub(r"<[^>]+>", "", line).strip()
        if line:
            out.append(line)
    return clean("\n".join(out))


def parse_vtt_segments(raw):
    timestamp = re.compile(
        r"(?:(\d{2,}):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+"
        r"(?:(\d{2,}):)?(\d{2}):(\d{2})\.(\d{3})"
    )

    def seconds(hours, minutes, seconds, milliseconds):
        return (
            int(hours or 0) * 3600
            + int(minutes) * 60
            + int(seconds)
            + int(milliseconds) / 1000
        )

    segments = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.splitlines()
        timing_index = next(
            (i for i, line in enumerate(lines) if "-->" in line), None
        )
        if timing_index is None:
            continue
        match = timestamp.search(lines[timing_index])
        if not match:
            continue
        start = seconds(*match.groups()[:4])
        end = seconds(*match.groups()[4:])
        text = " ".join(
            html.unescape(re.sub(r"<[^>]+>", "", line)).strip()
            for line in lines[timing_index + 1:]
            if line.strip()
        ).strip()
        text = clean(text)
        if text and end > start:
            segments.append({"start": start, "end": end, "text": text})
    return segments


def fetch_subtitle_segments(url, out_dir, player_client=None, langs="kab"):
    cmd = ["yt-dlp", url, "--write-subs", "--write-auto-subs",
           "--sub-langs", langs, "--sub-format", "vtt", "--skip-download",
           "--no-warnings", "--extractor-args", f"youtube:player_client={player_client or 'android'}",
           "-o", str(Path(out_dir) / "%(id)s.%(ext)s")]
    subprocess.run(cmd, capture_output=True, text=True)
    segments = []
    for vtt in sorted(Path(out_dir).glob("*.vtt")):
        segments.extend(parse_vtt_segments(vtt.read_text(encoding="utf-8", errors="ignore")))
    return segments


def fetch_subtitles(url, out_dir, player_client=None, langs="kab,fr,en,ar"):
    cmd = ["yt-dlp", url, "--write-subs", "--write-auto-subs",
           "--sub-langs", langs, "--sub-format", "vtt", "--skip-download",
           "--no-warnings", "--extractor-args", f"youtube:player_client={player_client or 'android'}",
           "-o", str(Path(out_dir) / "%(id)s.%(ext)s")]
    subprocess.run(cmd, capture_output=True, text=True)
    texts = []
    for vtt in sorted(Path(out_dir).glob("*.vtt")):
        body = clean_vtt(vtt.read_text(encoding="utf-8", errors="ignore"))
        if body:
            texts.append(body)
    return "\n".join(texts)


def clean(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_from_site(query, sites):
    for base in sites:
        try:
            r = requests.get(base, params={"q": query}, timeout=15,
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            text = soup.get_text("\n")
            if looks_like_lyrics(text):
                return clean(text)
        except requests.RequestException:
            continue
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    manifest = Path(cfg["paths"]["manifest"])
    lyrics_dir = Path(cfg["paths"]["lyrics_dir"])
    lyrics_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]

    got = 0
    for row in rows:
        vid = row["id"]
        out = lyrics_dir / f"{vid}.txt"
        if out.exists():
            continue
        text = ""
        if cfg["lyrics"].get("prefer_description", True):
            try:
                desc = fetch_description(row["url"])
                if looks_like_lyrics(desc):
                    text = clean(desc)
            except subprocess.CalledProcessError:
                pass
        if not text:
            text = fetch_from_site(f"{row.get('title')} paroles", cfg["lyrics"].get("sites", []))
        if text:
            out.write_text(text, encoding="utf-8")
            got += 1
            print(f"[lyrics] {vid} ok ({len(text)} chars)")
        else:
            print(f"[lyrics] {vid} no lyrics found")

    print(f"[lyrics] saved {got} lyric files -> {lyrics_dir}")


if __name__ == "__main__":
    main()