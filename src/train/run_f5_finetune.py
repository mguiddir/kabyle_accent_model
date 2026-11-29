import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from src.train.prepare_f5_manifest import build_manifest_rows, write_manifest


MIN_F5_VRAM_GIB = 14.0


def check_training_gpu():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to launch F5-TTS training") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("F5-TTS fine-tuning requires a CUDA GPU")
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gib < MIN_F5_VRAM_GIB:
        raise RuntimeError(
            f"F5-TTS training needs a much larger GPU; found {vram_gib:.1f} GiB "
            f"(minimum launcher guard: {MIN_F5_VRAM_GIB:.0f} GiB; upstream recommends 16 GB)"
        )
    print(f"[f5] training GPU: {torch.cuda.get_device_name(0)} ({vram_gib:.1f} GiB)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Common Voice data for F5-TTS and optionally fine-tune"
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--f5-repo", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train", action="store_true", help="launch fine-tuning after preparation")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.train:
        check_training_gpu()

    dataset_root = Path(args.dataset_root).resolve(strict=True)
    f5_repo = Path(args.f5_repo).resolve(strict=True)
    f5_data = f5_repo / "data"
    vocab_path = f5_data / "Emilia_ZH_EN_pinyin" / "vocab.txt"
    prepare_script = f5_repo / "src" / "f5_tts" / "train" / "datasets" / "prepare_csv_wavs.py"
    train_script = f5_repo / "src" / "f5_tts" / "train" / "finetune_cli.py"
    metadata_path = dataset_root / "metadata_train.csv"
    manifest_path = f5_data / "kabyle_finetune.csv"
    prepared_path = f5_data / "kabyle_pinyin"

    for required_path in (vocab_path, prepare_script, train_script, metadata_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"required F5 or dataset file not found: {required_path}")

    rows = build_manifest_rows(metadata_path, dataset_root, vocab_path)
    write_manifest(rows, manifest_path)
    print(f"[f5] validated {len(rows)} training clips")

    prepare_command = [
        sys.executable,
        str(prepare_script),
        str(manifest_path),
        str(prepared_path),
        "--workers",
        str(args.workers),
    ]
    subprocess.run(prepare_command, cwd=f5_repo, check=True)

    train_command = [
        sys.executable,
        str(train_script),
        "--exp_name",
        "F5TTS_v1_Base",
        "--dataset_name",
        "kabyle",
        "--learning_rate",
        "1e-5",
        "--batch_size_per_gpu",
        "1600",
        "--batch_size_type",
        "frame",
        "--max_samples",
        "8",
        "--grad_accumulation_steps",
        "2",
        "--epochs",
        "10",
        "--num_warmup_updates",
        "400",
        "--save_per_updates",
        "500",
        "--last_per_updates",
        "250",
        "--keep_last_n_checkpoints",
        "3",
        "--finetune",
        "--tokenizer",
        "pinyin",
    ]
    print(f"[f5] training command: {shlex.join(train_command)}")
    if not args.train:
        print("[f5] prepared training data; no model training was started")
        print("[f5] to train, rerun with --train")
        return

    subprocess.run(train_command, cwd=f5_repo, check=True)


if __name__ == "__main__":
    main()
