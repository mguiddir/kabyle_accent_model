import argparse
import json
from pathlib import Path

import yaml
from faster_whisper import WhisperModel


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def transcribe(model, path, language="ar"):
    segments, _ = model.transcribe(str(path), language=language, word_timestamps=True)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            words.append({"word": w.word, "start": w.start, "end": w.end, "prob": w.probability})
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="small")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seg_index = Path(cfg["paths"]["manifest"]).with_name("segments.jsonl")
    align_dir = Path(cfg["paths"]["align_dir"])
    align_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in seg_index.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"[align] loading whisper '{args.model}' (bootstrap; Kabyle ASR is weak - refine with MFA)")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    for row in rows:
        words = transcribe(model, row["path"])
        out = align_dir / f"{row['id']}.json"
        out.write_text(json.dumps({"id": row["id"], "words": words}, ensure_ascii=False), encoding="utf-8")
        print(f"[align] {row['id']}: {len(words)} word timings")

    print(f"[align] wrote {len(rows)} alignment files -> {align_dir}")


if __name__ == "__main__":
    main()