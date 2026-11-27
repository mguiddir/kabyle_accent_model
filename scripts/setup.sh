#!/usr/bin/env bash
set -euo pipefail

echo "==> Checking Xcode Command Line Tools"
if ! xcode-select -p >/dev/null 2>&1; then
  echo "ERROR: run 'xcode-select --install' first (opens a GUI dialog), then re-run this script."
  exit 1
fi

echo "==> Creating virtualenv (no sudo needed)"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

echo "==> Installing python deps (includes yt-dlp, faster-whisper, google-genai)"
pip install -r requirements.txt

echo "==> Installing static ffmpeg into ./bin (no sudo)"
mkdir -p bin
FF_URL=$(python - <<'PY'
import json, urllib.request
d = json.load(urllib.request.urlopen(
    "https://api.github.com/repos/eugeneware/ffmpeg-static/releases/latest"))
for a in d["assets"]:
    if a["name"] == "ffmpeg-darwin-x64":
        print(a["browser_download_url"]); break
PY
)
curl -L --max-time 300 -o bin/ffmpeg "$FF_URL"
chmod +x bin/ffmpeg
./bin/ffmpeg -version | head -1

echo "==> Done. Activate with: source .venv/bin/activate"
echo "    ffmpeg is at ./bin/ffmpeg and is added to PATH by the Makefile."