"""Material compartilhado pelos testes: um corpus pequeno em português, sempre igual."""

import random

import pytest

WORDS = (
    "o a de que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele "
    "das tem à seu sua ou ser quando muito há nos já está eu também só pelo pela até isso ela entre "
    "era depois sem mesmo aos ter seus quem nas me esse eles estão você tinha foram essa num nem suas "
    "meu às minha têm numa pelos elas havia seja qual será nós tenho lhe deles essas esses pelas este "
    "coração manhã ação informação opinião atenção razão irmã pão mãe avô avó você três mês inglês "
    "português café até já lá através além porém também ninguém alguém parabéns Bentinho Capitu "
    "Machado casa rua olhos tempo vida noite dia mundo amor livro palavra cidade memória história"
).split()


def make_text(n_sentences: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    sentences = []
    for index in range(n_sentences):
        size = rng.randint(4, 14)
        words = [rng.choice(WORDS) for _ in range(size)]
        words[0] = words[0].capitalize()
        end = rng.choice([".", ".", ".", "!", "?", "…"])
        if rng.random() < 0.15:
            words.insert(rng.randrange(1, size), str(rng.randint(1, 1999)))
        sentence = " ".join(words) + end
        sentences.append(sentence + ("\n\n" if index % 5 == 4 else " "))
    return "".join(sentences)


@pytest.fixture(scope="session")
def corpus_text() -> str:
    return make_text(1500)


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory, corpus_text):
    """Uma pasta com três arquivos: UTF-8, Latin-1 e Markdown."""
    root = tmp_path_factory.mktemp("corpus")
    third = len(corpus_text) // 3
    (root / "a.txt").write_text(corpus_text[:third], encoding="utf-8")
    (root / "b_latin1.txt").write_bytes(corpus_text[third : 2 * third].replace("…", "...").encode("latin-1"))
    (root / "c.md").write_text(corpus_text[2 * third :], encoding="utf-8")
    return root


def make_pdf(pages) -> bytes:
    """Monta um PDF simples, com texto de verdade, a partir de listas de linhas.

    Uma lista vazia vira uma página sem texto (como a de um PDF escaneado).
    """
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages))), len(pages))).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for index, lines in enumerate(pages):
        stream = b"BT /F1 11 Tf 14 TL 72 770 Td\n"
        for line in lines:
            escaped = line.encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
            stream += b"(" + escaped + b") Tj T*\n"
        stream += b"ET"
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                "/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (5 + 2 * index)
            ).encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def wrap_like_a_book(paragraphs, width: int = 62, lines_per_page: int = 18, header: str = "Memórias de Teste"):
    """Diagrama parágrafos como um livro: linhas de largura fixa, palavras divididas
    com hífen no fim da linha, cabeçalho e número em cada página."""
    lines = []
    for paragraph in paragraphs:
        current = ""
        for word in paragraph.split():
            while True:
                candidate = (current + " " + word).strip()
                if len(candidate) <= width:
                    current = candidate
                    break
                room = width - len(current) - 2  # espaço e hífen
                # Divide a palavra se couber um pedaço razoável e ela não tiver hífen próprio.
                if room >= 3 and len(word) - room >= 3 and word.isalpha():
                    lines.append(current + " " + word[:room] + "-")
                    current, word = "", word[room:]
                    continue
                lines.append(current)
                current = ""
        lines.append(current)
    pages = []
    for start in range(0, len(lines), lines_per_page):
        number = len(pages) + 1
        pages.append([f"{header} {number}"] + lines[start : start + lines_per_page] + [str(number)])
    return pages
