import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune a Kabyle TTS (XTTS v2) on the prepared corpus")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--data", default="data/train/metadata.csv")
    ap.add_argument("--run", action="store_true", help="actually launch training (needs GPU + TTS)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data = Path(args.data)
    if not data.exists():
        print(f"[train] ERROR: dataset not found: {data}\n"
              f"[train] build it first: python -m src.train.prepare_dataset --songs data/songs.jsonl")
        sys.exit(1)

    try:
        import torch
        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False

    cmd = [
        "tts", "--fine-tts", "--model_name", "xtts_v2",
        "--config_path", str(ROOT / "configs" / "xtts_kabyle.json"),
        "--language", "kab", "--num_gpus", "1",
    ]

    print("[train] dataset :", data)
    print("[train] CUDA    :", "yes" if cuda else "NO")
    if not cuda:
        print("[train] Fine-tuning a neural TTS on CPU is impractical (days).")
        print("[train] Run this on a GPU box / Google Colab:")
        print("        pip install -r requirements-train.txt")
        print("        " + " ".join(cmd))
        return
    if not args.run:
        print("[train] dry-run; pass --run to launch:")
        print("        " + " ".join(cmd))
        return

    print("[train] launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()