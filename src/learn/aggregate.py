from collections import Counter, defaultdict


def aggregate(pairs):
    votes = defaultdict(Counter)
    for word, ipa in pairs:
        word = word.strip().lower()
        ipa = ipa.strip()
        if word and ipa:
            votes[word][ipa] += 1
    lexicon = {w: c.most_common(1)[0][0] for w, c in votes.items()}
    return lexicon, votes


def write_lexicon(lexicon, votes, path):
    lines = ["# word\tipa\tcount\ttotal"]
    for word in sorted(lexicon):
        ipa = lexicon[word]
        lines.append(f"{word}\t{ipa}\t{votes[word][ipa]}\t{sum(votes[word].values())}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path