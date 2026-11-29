import re
import sys
import unicodedata
from pathlib import Path

OVERRIDES_PATH = Path(__file__).resolve().parents[2] / "data" / "g2p_overrides.tsv"
LEARNED_PATH = Path(__file__).resolve().parents[2] / "data" / "learn" / "learned_lexicon.tsv"

SINGLE = {
    "a": "a", "b": "b", "c": "ʃ", "d": "d", "e": "ə", "f": "f",
    "g": "ɡ", "h": "h", "i": "i", "j": "ʒ", "k": "k", "l": "l",
    "m": "m", "n": "n", "p": "p", "q": "q", "r": "r", "s": "s",
    "t": "t", "u": "u", "w": "w", "x": "χ", "y": "j", "z": "z",
    "ḍ": "ðˤ", "ḥ": "ħ", "ṭ": "tˤ", "ẓ": "zˤ", "ɣ": "ɣ",
    "ṣ": "sˤ", "ṛ": "rˤ", "ɛ": "ʕ",
    "č": "t͡ʃ", "ǧ": "d͡ʒ", "ğ": "d͡ʒ", "ţ": "t͡s", "ȥ": "d͡z",
}

DIGRAPHS = {
    "gh": "ɣ", "kh": "χ", "th": "θ", "dh": "ð",
    "ou": "u", "aa": "aː", "ee": "iː", "oo": "uː",
    "ai": "aj", "aw": "aw", "ew": "əw", "iw": "iw",
    "ay": "aj", "iy": "ij", "uu": "uː",
}

EXCEPTIONS = {
    "kabyle": "kabajl",
    "taqbaylit": "taqbaylit",
    "azul": "azul",
    "tanemmirt": "tanəmːirt",
}


def load_learned(path=LEARNED_PATH):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0]:
            EXCEPTIONS.setdefault(parts[0].lower(), parts[1])


def load_overrides(path=OVERRIDES_PATH):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 2:
            EXCEPTIONS[parts[0].lower()] = parts[1]


load_learned()
load_overrides()


def normalize(text):
    return unicodedata.normalize("NFC", text).lower()


def word_to_ipa(word):
    word = normalize(word)
    if word in EXCEPTIONS:
        return EXCEPTIONS[word]
    out = []
    i = 0
    n = len(word)
    while i < n:
        two = word[i:i + 2]
        if two in DIGRAPHS:
            out.append(DIGRAPHS[two])
            i += 2
            continue
        ch = word[i]
        if ch in SINGLE:
            out.append(SINGLE[ch])
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def text_to_ipa(text):
    text = normalize(text)
    letters = "a-zḍḥṭẓɣṣṛɛčǧğţȥ"
    tokens = re.findall(rf"[{letters}]+|[^{letters}]+", text)
    return "".join(
        word_to_ipa(token) if re.fullmatch(rf"[{letters}]+", token) else token
        for token in tokens
    )


def _demo():
    samples = [
        "Azul fell-iw",
        "Taqbaylit",
        "tanemmirt",
        "A win i d-yehhan",
    ]
    for s in samples:
        print(f"{s!r:30} -> {text_to_ipa(s)}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if "--demo" in sys.argv:
        _demo()
    else:
        print(text_to_ipa(" ".join(sys.argv[1:])))