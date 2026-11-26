import zipfile

import pytest

from mrklaus import readers
from mrklaus.readers import collect_files, detect_encoding, html_to_text, iter_text


def read(path):
    return "".join(iter_text(path))


def test_utf8_and_latin1_give_the_same_text(tmp_path):
    text = "A opinião do coração não muda.\nMaçã, pão e café.\n"
    utf8 = tmp_path / "u.txt"
    latin = tmp_path / "l.txt"
    utf8.write_text(text, encoding="utf-8")
    latin.write_bytes(text.encode("latin-1"))
    assert detect_encoding(utf8) == "utf-8"
    assert detect_encoding(latin) == "cp1252"
    assert read(utf8) == read(latin) == text


def test_bom_and_windows_line_endings(tmp_path):
    path = tmp_path / "w.txt"
    path.write_bytes(b"\xef\xbb\xbfprimeira\r\nsegunda\r\n")
    assert read(path) == "primeira\nsegunda\n"
    utf16 = tmp_path / "u16.txt"
    utf16.write_text("ação\n", encoding="utf-16")
    assert read(utf16) == "ação\n"


def test_large_files_are_read_in_pieces_that_end_on_a_line(tmp_path, monkeypatch):
    monkeypatch.setattr(readers, "_PIECE_CHARS", 50)
    text = "".join(f"linha número {i} com acentuação\n" for i in range(40))
    path = tmp_path / "big.txt"
    path.write_text(text, encoding="utf-8")
    pieces = list(iter_text(path))
    assert len(pieces) > 5
    assert all(piece.endswith("\n") for piece in pieces)
    assert "".join(pieces) == text


def test_binary_file_is_rejected(tmp_path):
    path = tmp_path / "foto.txt"
    path.write_bytes(b"\x89PNG\x00\x00\x01\x02" * 10)
    with pytest.raises(ValueError):
        read(path)


def test_html_to_text():
    html = (
        "<html><head><title>Título</title><style>p{color:red}</style></head><body>"
        "<h1>Capítulo&nbsp;1</h1><p>Primeiro <b>parágrafo</b>.</p><script>var x = 1;</script>"
        "<p>Segundo<br/>com quebra &amp; entidade.</p></body></html>"
    )
    assert html_to_text(html) == "Capítulo 1\n\nPrimeiro parágrafo.\n\nSegundo\ncom quebra & entidade.\n"


def test_epub(tmp_path):
    path = tmp_path / "livro.epub"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
            '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
        )
        archive.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf"><manifest>'
            '<item id="b" href="text/dois.xhtml"/><item id="a" href="text/um.xhtml"/>'
            '</manifest><spine><itemref idref="a"/><itemref idref="b"/></spine></package>',
        )
        archive.writestr("OEBPS/text/um.xhtml", "<html><body><p>Capítulo um.</p></body></html>")
        archive.writestr("OEBPS/text/dois.xhtml", "<html><body><p>Capítulo dois.</p></body></html>")
    text = read(path)
    # A ordem vem do spine (um, dois), não da ordem dos arquivos no zip.
    assert text.index("Capítulo um.") < text.index("Capítulo dois.")


def test_collect_files(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / ".oculto").mkdir()
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub" / "b.md").write_text("b")
    (tmp_path / "sub" / "dados.csv").write_text("c")
    (tmp_path / "foto.png").write_bytes(b"\x89PNG")
    (tmp_path / ".oculto" / "x.txt").write_text("x")
    (tmp_path / ".escondido.txt").write_text("x")

    names = [p.name for p in collect_files([str(tmp_path)])]
    assert names == ["a.txt", "b.md"]
    assert [p.name for p in collect_files([str(tmp_path)], ["csv"])] == ["a.txt", "b.md", "dados.csv"]
    # Um arquivo indicado diretamente entra mesmo com extensão desconhecida, e sem repetir.
    direct = collect_files([str(tmp_path / "sub" / "dados.csv"), str(tmp_path / "sub" / "dados.csv")])
    assert [p.name for p in direct] == ["dados.csv"]
    with pytest.raises(FileNotFoundError):
        collect_files([str(tmp_path / "nao_existe")])


def test_the_note_in_the_data_folder_is_not_training_text(tmp_path):
    (tmp_path / "LEIAME.md").write_text("Coloque aqui o material.")
    assert collect_files([str(tmp_path)]) == []
    (tmp_path / "livro.txt").write_text("texto")
    assert [p.name for p in collect_files([str(tmp_path)])] == ["livro.txt"]
    # Indicado diretamente ele entra: aí foi um pedido explícito.
    assert [p.name for p in collect_files([str(tmp_path / "LEIAME.md")])] == ["LEIAME.md"]


def test_pdf_without_pypdf_explains_what_to_do(tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pypdf":
            raise ImportError("sem pypdf")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4")
    with pytest.raises(RuntimeError, match="pip install pypdf"):
        read(path)
