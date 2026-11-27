import argparse
import json
import wave
from pathlib import Path

import numpy as np
import webrtcvad
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(n)
    assert sw == 2, "expected 16-bit pcm"
    data = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return data, sr


def write_wav(path, data, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.astype(np.int16).tobytes())


def speech_segments(data, sr, frame_ms=30, aggressiveness=2, pad_ms=300):
    vad = webrtcvad.Vad(aggressiveness)
    frame_len = int(sr * frame_ms / 1000)
    pad = int(sr * pad_ms / 1000)
    segs = []
    start = None
    for i in range(0, len(data) - frame_len, frame_len):
        frame = data[i:i + frame_len]
        voiced = vad.is_speech(frame.tobytes(), sr)
        if voiced and start is None:
            start = max(0, i - pad)
        if not voiced and start is not None:
            segs.append((start, i + pad))
            start = None
    if start is not None:
        segs.append((start, len(data)))
    return [(s, min(e, len(data))) for s, e in segs if e - s > sr * 0.4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    audio_dir = Path(cfg["paths"]["audio_dir"])
    seg_dir = Path(cfg["paths"]["segments_dir"])
    seg_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for wav in sorted(audio_dir.glob("*.wav")):
        data, sr = read_wav(wav)
        segs = speech_segments(data, sr)
        for k, (s, e) in enumerate(segs):
            clip = data[s:e]
            name = f"{wav.stem}_{k:03d}.wav"
            write_wav(seg_dir / name, clip, sr)
            manifest.append({
                "id": f"{wav.stem}_{k:03d}",
                "source": wav.stem,
                "path": str(seg_dir / name),
                "start": s / sr,
                "end": e / sr,
                "duration": (e - s) / sr,
            })
        print(f"[preprocess] {wav.name}: {len(segs)} segments")

    out = Path(cfg["paths"]["manifest"]).with_name("segments.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[preprocess] {len(manifest)} segments -> {seg_dir}, index -> {out}")


if __name__ == "__main__":
    main()