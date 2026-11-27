import argparse
import json
import re
from collections import Counter
from pathlib import Path

import yaml

from .kabyle_g2p import word_to_ipa, OVERRIDES_PATH

WORD_RE = re.compile(r"[A-Za-zÀ-ÿḍḤṭẓɣ]+")


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_vocab(cfg):
    lyrics_dir = Path(cfg["paths"]["lyrics_dir"])
    counts = Counter()
    for txt in sorted(lyrics_dir.glob("*.txt")):
        for w in WORD_RE.findall(txt.read_text(encoding="utf-8").lower()):
            counts[w] += 1
    return counts


def main():
    ap = argparse.ArgumentParser(description="Build a reviewable Kabyle lexicon from collected lyrics")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    counts = build_vocab(cfg)

    out = Path(cfg["paths"]["manifest"]).with_name("lexicon.tsv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("word\tipa\tcount\n")
        for word, c in counts.most_common():
            f.write(f"{word}\t{word_to_ipa(word)}\t{c}\n")

    print(f"[refine] {len(counts)} unique words -> {out}")
    print(f"[refine] correct wrong pronunciations in {OVERRIDES_PATH} (word<TAB>ipa), then re-run.")
    print(f"[refine] top words: {[w for w, _ in counts.most_common(10)]}")


if __name__ == "__main__":
    main()