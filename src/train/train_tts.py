import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MIN_TRAINING_VRAM_GIB = 6.0


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def has_training_vram(total_vram_gib):
    return total_vram_gib is not None and total_vram_gib >= MIN_TRAINING_VRAM_GIB


def main():
    ap = argparse.ArgumentParser(description="Fine-tune a Kabyle TTS (XTTS v2) on the prepared corpus")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument(
        "--data",
        default="data/train/common_voice_kabyle/metadata_train.csv",
    )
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
        total_vram_gib = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if cuda
            else None
        )
    except Exception:
        cuda = False
        total_vram_gib = None

    cmd = [
        "tts", "--fine-tts", "--model_name", "xtts_v2",
        "--config_path", str(ROOT / "configs" / "xtts_kabyle.json"),
        "--language", "kab", "--num_gpus", "1",
    ]

    print("[train] dataset :", data)
    print("[train] CUDA    :", "yes" if cuda else "NO")
    if cuda:
        print(
            "[train] VRAM    :",
            f"{total_vram_gib:.1f} GiB",
        )
    if not cuda:
        print("[train] Fine-tuning a neural TTS on CPU is impractical (days).")
        print("[train] Run this on a GPU box / Google Colab:")
        print("        pip install -r requirements-train.txt")
        print("        " + " ".join(cmd))
        return
    if not has_training_vram(total_vram_gib):
        print(
            "[train] ERROR: XTTS fine-tuning needs at least "
            f"{MIN_TRAINING_VRAM_GIB:.0f} GiB VRAM."
        )
        print(
            "[train] This MX130 has 2 GiB; training will not be launched."
        )
        print("[train] Use a GPU with at least 8 GiB VRAM or Google Colab.")
        return
    if not args.run:
        print("[train] dry-run; pass --run to launch:")
        print("        " + " ".join(cmd))
        return

    print("[train] launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()