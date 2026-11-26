import random
import re
import unicodedata
from collections import Counter

import pytest

from mrklaus.tokenizer import EOT, SPLIT_PATTERN, BPETokenizer, learn_merges

SAMPLES = [
    "",
    " ",
    "Olá, mundo!",
    "A opinião do coração não é informação.",
    "  espaços   duplos\t\ttabs\n\n\nlinhas  ",
    "números 1899, 12345678 e 3,14",
    "símbolos: _sublinhado_ #hash @arroba ½ ² €",
    "emoji 😀 e outros alfabetos: 日本語 Ελληνικά العربية",
    "linha\r\ncom\rretornos",
    "a" * 300,
]


def naive_merges(chunk_counts, n_merges, min_frequency=2):
    """BPE de referência: reconta tudo a cada fusão. Lento, mas óbvio."""
    words = {tuple(chunk.encode("utf-8")): count for chunk, count in chunk_counts.items()}
    merges = []
    for _ in range(n_merges):
        stats = Counter()
        for word, count in words.items():
            for pair in zip(word, word[1:]):
                stats[pair] += count
        if not stats:
            break
        best = min(stats, key=lambda pair: (-stats[pair], pair))
        if stats[best] < min_frequency:
            break
        new_id = 256 + len(merges)
        merges.append(best)
        merged = {}
        for word, count in words.items():
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            merged[tuple(out)] = merged.get(tuple(out), 0) + count
        words = merged
    return merges


def test_pre_tokenizer_never_loses_text():
    regex = re.compile(SPLIT_PATTERN)
    rng = random.Random(0)
    pool = "aáàãâçéêíóôõúü AZ_09²½\n\t  .,;:!?—–\"'()«»…€日本語😀  \r"
    for _ in range(3000):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
        assert "".join(regex.findall(text)) == text


@pytest.mark.parametrize("seed", range(6))
def test_incremental_training_matches_reference(seed):
    rng = random.Random(seed)
    alphabet = "abcdeé ã"
    chunks = Counter()
    for _ in range(rng.randint(5, 60)):
        chunk = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 9)))
        chunks[chunk] += rng.randint(1, 20)
    n_merges = rng.randint(1, 80)
    assert learn_merges(chunks, n_merges) == naive_merges(chunks, n_merges)


def test_training_matches_reference_on_real_text(corpus_text):
    chunks = Counter(re.findall(SPLIT_PATTERN, corpus_text[:20000]))
    assert learn_merges(chunks, 200) == naive_merges(chunks, 200)


def test_training_is_deterministic(corpus_text):
    first = BPETokenizer.train([corpus_text], 400)
    second = BPETokenizer.train([corpus_text[:5000], corpus_text[5000:]], 400)
    assert first.merges == BPETokenizer.train([corpus_text], 400).merges
    assert first.vocab_size == 400
    # Dividir o texto em pedaços (em fim de frase) não muda as contagens de forma relevante.
    assert second.vocab_size == 400


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip(corpus_text, text):
    tokenizer = BPETokenizer.train([corpus_text], 500)
    ids = tokenizer.encode(text)
    assert all(0 <= i < tokenizer.vocab_size for i in ids)
    assert tokenizer.decode(ids) == unicodedata.normalize("NFC", text)


def test_compresses_known_text(corpus_text):
    tokenizer = BPETokenizer.train([corpus_text], 600)
    ids = tokenizer.encode(corpus_text)
    assert len(ids) < 0.6 * len(corpus_text.encode("utf-8"))


def test_normalizes_decomposed_accents(corpus_text):
    tokenizer = BPETokenizer.train([corpus_text], 400)
    composed = "coração"
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed
    assert tokenizer.encode(decomposed) == tokenizer.encode(composed)


def test_special_tokens(corpus_text):
    tokenizer = BPETokenizer.train([corpus_text], 400)
    text = f"primeiro{EOT}segundo"
    plain = tokenizer.encode(text)
    special = tokenizer.encode(text, allow_special=True)
    assert tokenizer.eot_id == tokenizer.vocab_size - 1
    assert tokenizer.eot_id not in plain
    assert special.count(tokenizer.eot_id) == 1
    assert tokenizer.decode(plain) == text
    assert tokenizer.decode(special) == text
    assert tokenizer.decode(special, skip_special=True) == "primeirosegundo"


def test_save_and_load(tmp_path, corpus_text):
    tokenizer = BPETokenizer.train([corpus_text], 400)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded == tokenizer
    assert loaded.encode("A opinião da Capitu.") == tokenizer.encode("A opinião da Capitu.")
    assert BPETokenizer.from_dict(tokenizer.to_dict()) == tokenizer


def test_stream_decoder_handles_split_characters():
    tokenizer = BPETokenizer()  # sem fusões: um token por byte, todo acento fica dividido
    text = "ação 😀 fim"
    decoder = tokenizer.stream_decoder()
    pieces = [decoder.feed(i) for i in tokenizer.encode(text)]
    assert "�" not in "".join(pieces)
    assert "".join(pieces) + decoder.flush() == text


def test_small_text_stops_early():
    tokenizer = BPETokenizer.train(["abc abc abd"], 5000)
    assert tokenizer.vocab_size < 300
    assert tokenizer.decode(tokenizer.encode("abc abd xyz")) == "abc abd xyz"


def test_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        BPETokenizer.train(["texto"], 100)
    with pytest.raises(ValueError):
        BPETokenizer(merges=[(300, 301)])
    with pytest.raises(ValueError):
        BPETokenizer().decode([999999])
