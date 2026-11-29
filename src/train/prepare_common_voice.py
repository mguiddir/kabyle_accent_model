import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import tarfile
import wave
from pathlib import Path, PurePosixPath, PureWindowsPath


ROOT = Path(__file__).resolve().parents[2]


def find_ffmpeg():
    bundled_names = ("ffmpeg.exe", "ffmpeg") if os.name == "nt" else ("ffmpeg",)
    for name in bundled_names:
        candidate = ROOT / "bin" / name
        if candidate.is_file():
            return str(candidate)
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = find_ffmpeg()


def find_tsv(root):
    candidates = [
        root / "validated.tsv",
        root / "train.tsv",
        root / "dev.tsv",
        root / "test.tsv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    matches = list(root.rglob("validated.tsv"))
    if matches:
        return matches[0]
    matches = list(root.rglob("train.tsv"))
    return matches[0] if matches else None


def find_duration_tsv(root):
    direct = root / "clip_durations.tsv"
    if direct.is_file():
        return direct
    matches = list(root.rglob("clip_durations.tsv"))
    return matches[0] if matches else None


def find_clips(root):
    direct = root / "clips"
    if direct.is_dir():
        return direct
    for match in root.rglob("clips"):
        if match.is_dir():
            return match
    return direct


def copy_tar_member(tar, member, target):
    source = tar.extractfile(member)
    if source is None:
        raise ValueError(f"Could not read archive member: {member.name}")
    partial = target.with_name(target.name + ".part")
    partial.unlink(missing_ok=True)
    with source, partial.open("wb") as output:
        shutil.copyfileobj(source, output)
    os.replace(partial, target)


def extract_metadata(archive, extract_dir):
    extract_dir.mkdir(parents=True, exist_ok=True)
    required = {
        name
        for name in ("validated.tsv", "clip_durations.tsv")
        if not (extract_dir / name).is_file()
    }
    if not required:
        return

    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            archive_path = PurePosixPath(member.name)
            if archive_path.name not in required or "kab" not in archive_path.parts:
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported metadata member: {member.name}")
            copy_tar_member(tar, member, extract_dir / archive_path.name)
            required.remove(archive_path.name)
            if not required:
                break

    if required:
        missing = ", ".join(sorted(required))
        raise FileNotFoundError(f"Common Voice archive is missing metadata: {missing}")


def clip_basename(value):
    posix_path = PurePosixPath(value)
    windows_path = PureWindowsPath(value)
    if (
        not value
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or windows_path.drive
        or ".." in posix_path.parts
        or ".." in windows_path.parts
        or posix_path.name != windows_path.name
    ):
        raise ValueError(f"Unsafe Common Voice clip path: {value}")
    return posix_path.name


def select_training_rows(tsv, duration_tsv, gender, limit_seconds):
    durations = {}
    with duration_tsv.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required_fields = {"clip", "duration[ms]"}
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError("clip_durations.tsv is missing clip or duration[ms]")
        for row in reader:
            try:
                durations[row["clip"]] = float(row["duration[ms]"]) / 1000
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid clip duration for {row.get('clip', '<unknown>')}"
                ) from exc

    selected = []
    accumulated = 0.0
    totals = {"train": 0.0, "dev": 0.0, "test": 0.0}
    with tsv.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        required_fields = {"path", "sentence"}
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError("validated.tsv is missing path or sentence columns")
        if gender and "gender" not in reader.fieldnames:
            raise ValueError("validated.tsv has no self-declared gender column")

        for row in reader:
            if accumulated >= limit_seconds:
                break
            if not matches_gender(row, gender):
                continue

            name = clip_basename(row["path"])
            duration = durations.get(name)
            if duration is None or duration < 2.0 or duration > 12.0:
                continue

            client_id = row.get("client_id") or name
            split = split_for_speaker(client_id)
            if split != "train" and totals[split] >= limit_seconds * 0.05:
                continue
            if duration > limit_seconds - accumulated:
                break

            selected.append(
                {
                    "path": name,
                    "text": " ".join(row["sentence"].split()),
                    "duration": duration,
                    "split": split,
                }
            )
            accumulated += duration
            totals[split] += duration
    return selected


def extract_selected_clips(archive, clips_dir, clip_names):
    remaining = set(clip_names)
    if not remaining:
        return
    clips_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            archive_path = PurePosixPath(member.name)
            if len(archive_path.parts) < 2 or archive_path.parts[-2] != "clips":
                continue
            name = archive_path.name
            if name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported audio member: {member.name}")

            target = clips_dir / name
            if target.is_file() and target.stat().st_size == member.size:
                remaining.remove(name)
            else:
                copy_tar_member(tar, member, target)
                remaining.remove(name)
            if not remaining:
                break

    if remaining:
        missing = ", ".join(sorted(remaining)[:5])
        raise FileNotFoundError(f"Selected clips missing from archive: {missing}")


def wav_duration(path):
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def split_for_speaker(client_id):
    value = int(hashlib.sha256(client_id.encode()).hexdigest()[:8], 16)
    bucket = value % 100
    if bucket < 90:
        return "train"
    if bucket < 95:
        return "dev"
    return "test"


def matches_gender(row, gender):
    if gender is None:
        return True
    value = (row.get("gender") or "").strip().lower()
    return value in {"female", "female_feminine"}


def main():
    parser = argparse.ArgumentParser(
        description="Build a bounded Kabyle TTS dataset from a Mozilla Common Voice archive"
    )
    parser.add_argument("--archive", required=True)
    parser.add_argument("--out", default="data/train/common_voice_kabyle")
    parser.add_argument("--hours", type=float, default=20.0)
    parser.add_argument("--gender", choices=["female"])
    args = parser.parse_args()

    archive = Path(args.archive).expanduser().resolve()
    if not archive.is_file():
        parser.exit(1, f"ERROR: archive not found: {archive}\n")
    if not FFMPEG:
        parser.exit(1, "ERROR: ffmpeg not found\n")

    work = ROOT / "data" / "common_voice" / "extracted"
    work.mkdir(parents=True, exist_ok=True)
    tsv = find_tsv(work)
    duration_tsv = find_duration_tsv(work)
    if not tsv or not duration_tsv:
        extract_metadata(archive, work)
        tsv = find_tsv(work)
        duration_tsv = find_duration_tsv(work)
    if not tsv or not duration_tsv:
        parser.exit(1, "ERROR: required Common Voice metadata was not found\n")
    clips = find_clips(work)
    if not clips.is_dir():
        clips.mkdir(parents=True, exist_ok=True)

    out = (ROOT / args.out).resolve()
    wav_dir = out / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    limit_seconds = args.hours * 3600
    accumulated = 0.0
    totals = {"train": 0.0, "dev": 0.0, "test": 0.0}
    rows = {"train": [], "dev": [], "test": []}
    selected = select_training_rows(tsv, duration_tsv, args.gender, limit_seconds)
    if not selected:
        parser.exit(1, "ERROR: no usable Common Voice clips matched the selection\n")
    print(f"[commonvoice] selected {len(selected)} source clips; extracting audio")
    extract_selected_clips(archive, clips, [row["path"] for row in selected])

    for row in selected:
        source_mp3 = clips / row["path"]
        name = f"{Path(row['path']).stem}.wav"
        output = wav_dir / name
        result = subprocess.run(
            [
                str(FFMPEG),
                "-v",
                "error",
                "-y",
                "-i",
                str(source_mp3),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-map",
                "0:a:0",
                str(output),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            output.unlink(missing_ok=True)
            continue

        duration = wav_duration(output)
        if duration < 2.0 or duration > 12.0:
            output.unlink(missing_ok=True)
            continue

        if duration > limit_seconds - accumulated:
            output.unlink(missing_ok=True)
            break

        split = row["split"]
        accumulated += duration
        totals[split] += duration
        rows[split].append(
            {
                "audio": str(output),
                "text": row["text"],
                "duration": round(duration, 2),
            }
        )

    for split, split_rows in rows.items():
        metadata = out / f"metadata_{split}.csv"
        with metadata.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(
                target,
                fieldnames=["audio", "text", "duration"],
                delimiter="|",
            )
            writer.writeheader()
            writer.writerows(split_rows)
        print(
            f"[commonvoice] {split}: {len(split_rows)} clips "
            f"({totals[split] / 3600:.2f} h)"
        )

    print(
        f"[commonvoice] selected {accumulated / 3600:.2f} h "
        f"from {tsv}"
    )


if __name__ == "__main__":
    main()
