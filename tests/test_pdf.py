import pytest

from conftest import make_pdf, wrap_like_a_book
from mrklaus.data import load_meta, prepare_dataset
from mrklaus.readers import clean_pdf_pages, extract_text, read_pdf_pages

pypdf = pytest.importorskip("pypdf")

PARAGRAPHS = [
    "Quando o trem das seis e quarenta parou na estação de Santa Rita, ninguém desceu. O chefe da "
    "estação, um homem magro que usava o mesmo paletó cinzento havia vinte anos, olhou para o relógio "
    "da plataforma, depois para o relógio do bolso, e concluiu que os dois estavam errados.",
    "— Hoje não vem ninguém — disse ele ao cachorro, que dormia encostado na bilheteria.",
    "O cachorro não respondeu. Tinha aprendido, ao longo de muitos invernos, que as conversas do chefe "
    "não exigiam resposta, apenas companhia. Levantou uma orelha, por educação, e voltou a dormir.",
    "A cidade ficava a dois quilômetros dali, escondida atrás de um morro coberto de eucaliptos. Nos "
    "tempos em que a fábrica de tecidos ainda funcionava, a estação recebia quatro composições por dia, "
    "e havia carregadores, vendedores de pastel e meninos que ofereciam jornais na plataforma.",
    "Foi por isso que ele estranhou quando, na manhã seguinte, encontrou uma mala no banco da "
    "plataforma. Era uma mala pequena, de couro marrom, com as iniciais gravadas perto da alça.",
    "Pensou em telefonar para a central. Depois lembrou que o telefone estava mudo desde março, e que a "
    "central costumava responder às perguntas difíceis com formulários. Sentou-se ao lado da mala e esperou.",
    "Naquela noite choveu. A água descia pelas calhas com um barulho de conversa distante, e o chefe "
    "acordou várias vezes com a impressão de ter ouvido passos na plataforma da estação.",
]


def as_text(pages) -> str:
    return clean_pdf_pages(["\n".join(lines) for lines in pages])


def test_book_layout_becomes_running_text():
    pages = wrap_like_a_book(PARAGRAPHS * 2)
    raw = "\n".join("\n".join(lines) for lines in pages)
    assert len(pages) >= 3
    assert raw.count("-\n") >= 5  # o teste só vale se houver palavras divididas
    assert "Memórias de Teste" in raw

    text = as_text(pages)
    assert "Memórias de Teste" not in text  # cabeçalho repetido removido
    assert not any(line.strip().isdigit() for line in text.splitlines())  # números de página também
    # O conteúdo é exatamente o original: palavras divididas foram emendadas.
    assert " ".join(text.split()) == " ".join(" ".join(PARAGRAPHS * 2).split())
    # E os parágrafos voltaram a ser linhas inteiras, não as linhas curtas da folha.
    assert len(text.splitlines()) <= len(PARAGRAPHS) * 2
    assert sum(line in PARAGRAPHS for line in text.splitlines()) >= len(PARAGRAPHS)


@pytest.mark.parametrize(
    "lines,expected",
    [
        # Palavra dividida que aparece inteira em outro lugar: o hífen sai.
        (["a estação estava vazia e fria naquela manhã de julho quando a es-", "tação recebeu o trem."],
         "a estação estava vazia e fria naquela manhã de julho quando a estação recebeu o trem."),
        # Verbo + pronome: o hífen é de verdade e fica.
        (["o chefe olhou para o banco da plataforma e depois levantou-", "se devagar da cadeira."],
         "o chefe olhou para o banco da plataforma e depois levantou-se devagar da cadeira."),
        (["ela disse que ia vender a casa mas depois resolveu não vendê-", "la por enquanto."],
         "ela disse que ia vender a casa mas depois resolveu não vendê-la por enquanto."),
        # Composto que aparece com hífen em outra linha.
        (["o guarda-chuva ficou esquecido na estação e ninguém buscou o guarda-", "chuva naquele dia."],
         "o guarda-chuva ficou esquecido na estação e ninguém buscou o guarda-chuva naquele dia."),
    ],
)  # fmt: skip
def test_line_end_hyphens(lines, expected):
    assert clean_pdf_pages(["\n".join(lines)]).strip() == expected


def test_hyphens_in_a_document_that_divides_words():
    # Muitas linhas terminando em hífen: o documento divide palavras, então um pedaço
    # desconhecido é emendado, mesmo quando termina parecido com um pronome.
    lines = [
        "o trem chegou à plataforma exatamente às seis da ma-", "nhã e o chefe olhou para o relógio da esta-",
        "ção com a calma de quem já tinha visto mui-", "tas chegadas iguais àquela, rapidamen-",
        "te esquecidas por todos os que passavam com as five-", "las das malas apertadas.",
    ]  # fmt: skip
    text = clean_pdf_pages(["\n".join(lines)])
    for word in ("manhã", "estação", "muitas", "rapidamente", "fivelas"):
        assert word in text
    assert "-" not in text


def test_typographic_details():
    page = "desconﬁar da ﬂor azul e do hífen in­visível, meio‐dia"
    assert clean_pdf_pages([page]).strip() == "desconfiar da flor azul e do hífen invisível, meio-dia"
    assert clean_pdf_pages(["", "   ", "\n\n"]) == ""


def test_headers_are_kept_when_they_do_not_repeat():
    pages = [["Capítulo um", "Texto da primeira página que segue normalmente até o fim da linha."],
             ["Capítulo dois", "Texto da segunda página que segue normalmente até o fim da linha."],
             ["Capítulo três", "Texto da terceira página que segue normalmente até o fim da linha."]]  # fmt: skip
    text = as_text(pages)
    assert all(title in text for title in ("Capítulo um", "Capítulo dois", "Capítulo três"))


def test_reading_a_real_pdf_file(tmp_path):
    pages = wrap_like_a_book(PARAGRAPHS * 2)
    path = tmp_path / "livro.pdf"
    path.write_bytes(make_pdf(pages))

    raw_pages = read_pdf_pages(path)
    assert len(raw_pages) == len(pages)
    assert "estação" in raw_pages[0]  # os acentos sobrevivem à extração

    text, info = extract_text(path)
    assert info == {"pages": len(pages), "empty_pages": 0}
    assert " ".join(text.split()) == " ".join(" ".join(PARAGRAPHS * 2).split())
    raw, _ = extract_text(path, pdf_raw=True)
    assert "Memórias de Teste" in raw and "Memórias de Teste" not in text


def test_prepare_with_pdfs(tmp_path, corpus_text, capsys):
    source = tmp_path / "meus_pdfs"
    source.mkdir()
    (source / "livro.pdf").write_bytes(make_pdf(wrap_like_a_book(PARAGRAPHS * 6)))
    (source / "outro.pdf").write_bytes(make_pdf(wrap_like_a_book(PARAGRAPHS[::-1] * 6, header="Outro Livro")))
    (source / "escaneado.pdf").write_bytes(make_pdf([[], [], [], []]))
    (source / "quebrado.pdf").write_bytes(b"isto nao e um pdf")
    (source / "notas.txt").write_text(corpus_text[:3000], encoding="utf-8")
    out = tmp_path / "processado"

    meta = prepare_dataset([str(source)], out, vocab_size=400)
    printed = capsys.readouterr().out
    # Os dois PDFs bons e o .txt entram; o escaneado e o quebrado são pulados com aviso.
    assert meta["n_files"] == 3
    assert sorted(name.rsplit("/", 1)[-1] for name in meta["skipped_files"]) == ["escaneado.pdf", "quebrado.pdf"]
    assert "escaneado.pdf" in printed and "OCR" in printed
    assert "quebrado.pdf" in printed
    extracted = sorted(p.name for p in (out / "texto_extraido").iterdir())
    assert extracted == ["0002_livro.txt", "0003_outro.txt"]
    saved = "".join(p.read_text(encoding="utf-8") for p in (out / "texto_extraido").iterdir())
    assert "ninguém desceu" in saved and "Outro Livro" not in saved
    assert load_meta(out)["train_tokens"] > 1000

    # Preparar de novo não acumula arquivos velhos na pasta de texto extraído.
    prepare_dataset([str(source / "livro.pdf")], out, vocab_size=400, verbose=False)
    assert len(list((out / "texto_extraido").iterdir())) == 1


def test_only_scanned_pdfs_is_an_error(tmp_path):
    (tmp_path / "foto.pdf").write_bytes(make_pdf([[], []]))
    with pytest.raises(ValueError, match="OCR"):
        prepare_dataset([str(tmp_path)], tmp_path / "out", verbose=False)
