import sys

from .kabyle_g2p import word_to_ipa
import re

WORD_RE = re.compile(r"[A-Za-zÀ-ÿḍḤṭẓɣ]+")


def to_ssml(text, voice="en-US", lang="kab-Latn"):
    parts = [f'<speak><voice name="{voice}" lang="{lang}">']
    pos = 0
    for m in WORD_RE.finditer(text):
        gap = text[pos:m.start()]
        if gap.strip():
            parts.append(gap)
        word = m.group(0)
        ipa = word_to_ipa(word.lower())
        parts.append(f'<phoneme alphabet="ipa" ph="{ipa}">{word}</phoneme>')
        pos = m.end()
    tail = text[pos:]
    if tail.strip():
        parts.append(tail)
    parts.append("</voice></speak>")
    return "".join(parts)


def _demo():
    print(to_ssml("Azul fell-iw, tanemmirt"))


if __name__ == "__main__":
    if "--demo" in sys.argv or len(sys.argv) == 1:
        _demo()
    else:
        print(to_ssml(" ".join(sys.argv[1:])))