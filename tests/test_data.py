import json

import numpy as np
import pytest

from mrklaus.data import TokenDataset, _pick_val_ranges, load_meta, pick_start_ids, prepare_dataset
from mrklaus.tokenizer import BPETokenizer


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory, corpus_dir):
    out = tmp_path_factory.mktemp("processado")
    prepare_dataset([str(corpus_dir)], out, vocab_size=400, val_fraction=0.1, verbose=False)
    return out


def test_prepare_writes_everything(dataset_dir, corpus_text):
    meta = load_meta(dataset_dir)
    tokenizer = BPETokenizer.load(dataset_dir / "tokenizer.json")
    train = np.fromfile(dataset_dir / "train.bin", dtype=meta["dtype"])
    val = np.fromfile(dataset_dir / "val.bin", dtype=meta["dtype"])

    assert meta["vocab_size"] == tokenizer.vocab_size == 400
    assert meta["train_tokens"] == len(train) and meta["val_tokens"] == len(val)
    assert meta["n_files"] == 3
    assert not (dataset_dir / "all.bin.tmp").exists()
    assert train.max() < tokenizer.vocab_size and val.max() < tokenizer.vocab_size
    # Um marcador de fim de documento por arquivo.
    assert int((train == tokenizer.eot_id).sum() + (val == tokenizer.eot_id).sum()) == 3
    # A validação fica perto da fração pedida.
    assert 0.05 < len(val) / (len(train) + len(val)) < 0.15
    # O arquivo em Latin-1 foi lido direito: nenhum caractere quebrado.
    assert "�" not in tokenizer.decode(train.tolist()) + tokenizer.decode(val.tolist())
    assert "coração" in tokenizer.decode(train.tolist())


def test_train_and_val_together_are_the_whole_corpus(tmp_path, corpus_text):
    source = tmp_path / "texto.txt"
    source.write_text(corpus_text, encoding="utf-8")
    out = tmp_path / "out"
    prepare_dataset([str(source)], out, vocab_size=400, val_fraction=0.1, verbose=False)
    tokenizer = BPETokenizer.load(out / "tokenizer.json")
    expected = tokenizer.encode(corpus_text) + [tokenizer.eot_id]
    train = np.fromfile(out / "train.bin", dtype="uint16").tolist()
    val = np.fromfile(out / "val.bin", dtype="uint16").tolist()
    assert sorted(train + val) == sorted(expected)
    assert len(train) + len(val) == len(expected)
    # Sem validação, o treino é exatamente o corpus, na ordem.
    prepare_dataset([str(source)], out, vocab_size=400, val_fraction=0.0, verbose=False)
    assert np.fromfile(out / "train.bin", dtype="uint16").tolist() == expected
    assert (out / "val.bin").stat().st_size == 0


def test_reusing_a_tokenizer(tmp_path, corpus_dir, dataset_dir):
    tokenizer = BPETokenizer.load(dataset_dir / "tokenizer.json")
    out = tmp_path / "outro"
    prepare_dataset([str(corpus_dir / "a.txt")], out, tokenizer=tokenizer, verbose=False)
    assert BPETokenizer.load(out / "tokenizer.json") == tokenizer


def test_output_folder_inside_input_is_not_read(tmp_path, corpus_text):
    (tmp_path / "texto.txt").write_text(corpus_text[:20000], encoding="utf-8")
    out = tmp_path / "processado"
    out.mkdir()
    (out / "lixo.txt").write_text("isto não é corpus " * 50, encoding="utf-8")
    meta = prepare_dataset([str(tmp_path)], out, vocab_size=300, verbose=False)
    assert meta["n_files"] == 1


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_dataset([str(tmp_path)], tmp_path / "out", verbose=False)
    (tmp_path / "curto.txt").write_text("oi")
    with pytest.raises(ValueError):
        prepare_dataset([str(tmp_path)], tmp_path / "out", vocab_size=300, verbose=False)
    with pytest.raises(FileNotFoundError):
        load_meta(tmp_path / "nao_existe")


@pytest.mark.parametrize("n_tokens,fraction", [(100, 0.05), (5000, 0.05), (60000, 0.05), (3_000_000, 0.05), (10**8, 0.01)])
def test_val_ranges(n_tokens, fraction):
    ranges = _pick_val_ranges(n_tokens, fraction, seed=1)
    total = sum(end - start for start, end in ranges)
    assert all(0 <= start < end <= n_tokens for start, end in ranges)
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))  # em ordem e sem sobreposição
    assert total <= max(1, int(n_tokens * fraction * 1.3))
    if n_tokens >= 5000:
        assert total >= int(n_tokens * fraction * 0.7)
    assert ranges == _pick_val_ranges(n_tokens, fraction, seed=1)
    assert _pick_val_ranges(n_tokens, 0.0, seed=1) == []


def test_batches(dataset_dir):
    meta = json.loads((dataset_dir / "meta.json").read_text())
    dataset = TokenDataset(dataset_dir / "train.bin", meta["dtype"])
    rng = np.random.default_rng(0)
    x, y = dataset.random_batch(8, 16, rng)
    assert x.shape == y.shape == (8, 16)
    assert x.dtype.is_floating_point is False
    assert (x[:, 1:] == y[:, :-1]).all()  # y é x deslocado em um token

    first = [(a.clone(), b.clone()) for a, b in dataset.fixed_batches(4, 16, 3)]
    second = list(dataset.fixed_batches(4, 16, 3))
    assert len(first) == 3
    assert all((a == c).all() and (b == d).all() for (a, b), (c, d) in zip(first, second))

    # Pedir mais janelas do que cabem devolve só as que cabem.
    assert sum(a.shape[0] for a, _ in dataset.fixed_batches(4, 16, 10**6)) == (len(dataset) - 1) // 16
    with pytest.raises(ValueError):
        dataset.random_batch(2, len(dataset), rng)


def test_empty_dataset(tmp_path):
    path = tmp_path / "val.bin"
    path.write_bytes(b"")
    dataset = TokenDataset(path)
    assert len(dataset) == 0
    assert list(dataset.fixed_batches(4, 16, 3)) == []


def test_data_folder_with_only_the_note_asks_for_material(tmp_path):
    folder = tmp_path / "dados"
    folder.mkdir()
    (folder / "LEIAME.md").write_text("Coloque aqui o material.", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Não achei nenhum arquivo"):
        prepare_dataset([str(folder)], tmp_path / "processado", verbose=False)
    assert not (tmp_path / "processado").exists()


def start_of(tmp_path, texts):
    """Prepara um corpus com um arquivo por texto e devolve (contexto inicial, tokenizer, tokens)."""
    source = tmp_path / "textos"
    source.mkdir()
    for index, text in enumerate(texts):
        (source / f"{index:03d}.txt").write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    meta = prepare_dataset([str(source)], out, vocab_size=300, val_fraction=0.0, verbose=False)
    tokenizer = BPETokenizer.load(out / "tokenizer.json")
    tokens = TokenDataset(out / "train.bin", meta["dtype"]).data
    return pick_start_ids(tokens, tokenizer), tokenizer, tokens.tolist()


def test_one_book_starts_from_a_line_break_not_from_the_end_marker(tmp_path, corpus_text):
    # Em um livro só, o marcador de fim de documento aparece uma única vez e o modelo
    # nunca vê o que vem depois dele: partir dali dava amostras de lixo o treino inteiro.
    start, tokenizer, tokens = start_of(tmp_path, [corpus_text])
    assert tokens.count(tokenizer.eot_id) == 1
    assert start == tokenizer.encode("\n")


def test_indented_paragraphs_start_from_their_own_line_break(tmp_path, corpus_text):
    start, tokenizer, tokens = start_of(tmp_path, [corpus_text.replace("\n\n", "\n    ")])
    text = tokenizer.decode(start)
    assert "\n" in text and not text.strip()
    assert tokens.count(start[0]) >= 16


def test_text_without_line_breaks_starts_from_its_most_common_token(tmp_path, corpus_text):
    start, tokenizer, tokens = start_of(tmp_path, [corpus_text.replace("\n", " ")])
    assert len(start) == 1 and start[0] != tokenizer.eot_id
    assert tokens.count(start[0]) == max(tokens.count(token) for token in set(tokens))


def test_many_documents_without_line_breaks_start_from_the_end_marker(tmp_path, corpus_text):
    sentences = [part.strip() for part in corpus_text.replace("\n", " ").split(". ") if part.strip()][:80]
    start, tokenizer, tokens = start_of(tmp_path, sentences)
    assert tokens.count(tokenizer.eot_id) == 80
    assert start == [tokenizer.eot_id]


def test_start_of_an_empty_dataset(dataset_dir):
    tokenizer = BPETokenizer.load(dataset_dir / "tokenizer.json")
    assert pick_start_ids(np.zeros(0, dtype="uint16"), tokenizer) == tokenizer.encode("\n")
