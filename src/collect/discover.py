import argparse
import json
import subprocess
from pathlib import Path

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def yt_search(query, n):
    cmd = [
        "yt-dlp",
        f"ytsearch{n}:{query}",
        "--dump-json",
        "--flat-playlist",
        "--no-warnings",
        "--skip-download",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    items = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def normalize(item, query):
    vid = item.get("id")
    return {
        "id": vid,
        "title": item.get("title"),
        "url": item.get("url") or f"https://www.youtube.com/watch?v={vid}",
        "uploader": item.get("uploader") or item.get("channel"),
        "duration": item.get("duration"),
        "query": query,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["discover"]
    out_path = Path(cfg["paths"]["manifest"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    rows = []
    queries = list(d.get("queries", []))
    queries += [f"{a} song" for a in d.get("artists", [])]

    for q in queries:
        print(f"[discover] {q}")
        for item in yt_search(q, d["max_results_per_query"]):
            row = normalize(item, q)
            vid = row["id"]
            if not vid or vid in seen:
                continue
            dur = row.get("duration") or 0
            if dur and not (d["min_duration_sec"] <= dur <= d["max_duration_sec"]):
                continue
            seen.add(vid)
            rows.append(row)

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[discover] wrote {len(rows)} candidates -> {out_path}")


if __name__ == "__main__":
    main()