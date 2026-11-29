from src.g2p.kabyle_g2p import text_to_ipa, word_to_ipa
from src.g2p.ssml import to_ssml


def test_single_letters():
    assert word_to_ipa("kab") == "kab"
    assert word_to_ipa("c") == "ʃ"
    assert word_to_ipa("j") == "ʒ"
    assert word_to_ipa("x") == "χ"


def test_digraphs():
    assert word_to_ipa("gh") == "ɣ"
    assert word_to_ipa("kh") == "χ"
    assert word_to_ipa("ou") == "u"
    assert word_to_ipa("aa") == "aː"


def test_phonemes_from_kabyle_phonetics_reference():
    assert word_to_ipa("ṣṛḍṭẓɛ") == "sˤrˤðˤtˤzˤʕ"
    assert word_to_ipa("čǧğţȥ") == "t͡ʃd͡ʒd͡ʒt͡sd͡z"
    assert word_to_ipa("t") == "t"
    assert word_to_ipa("tt") == "tt"


def test_nfc_normalizes_decomposed_graphemes():
    assert text_to_ipa("s\u0323") == "sˤ"


def test_exceptions_and_text():
    assert word_to_ipa("tanemmirt") == "tanəmːirt"
    assert "azul" in text_to_ipa("Azul fell-iw")


def test_ssml_wraps_phoneme():
    out = to_ssml("Azul")
    assert "<speak" in out and "<phoneme" in out and 'alphabet="ipa"' in out