"""Leitura dos arquivos de treino: texto puro, HTML, EPUB, PDF e registros em JSON.

Texto puro é lido direto. PDF, EPUB e HTML passam antes por ``extract_text``,
que devolve só o texto corrido, sem a diagramação. Arquivos ``.json`` e
``.jsonl`` de conjuntos de dados guardam vários documentos, um por registro
(ver ``records.py``).
"""

from __future__ import annotations

import codecs
import logging
import posixpath
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple
from xml.etree import ElementTree

from .records import RECORD_EXTS, iter_file_texts

PLAIN_EXTS = {".txt", ".md", ".markdown", ".text", ".rst"}
HTML_EXTS = {".html", ".htm", ".xhtml"}
EPUB_EXTS = {".epub"}
PDF_EXTS = {".pdf"}
DEFAULT_EXTS = PLAIN_EXTS | HTML_EXTS | EPUB_EXTS | PDF_EXTS | RECORD_EXTS
# O bilhete que vem na pasta dados/ explica o que colocar ali; não é material de treino.
IGNORED_NAMES = {"leiame.md"}

_PIECE_CHARS = 4 * 1024 * 1024  # textos grandes são lidos em pedaços deste tamanho


def collect_files(inputs: Sequence[str], extra_exts: Iterable[str] = ()) -> List[Path]:
    """Lista os arquivos de texto em ``inputs`` (arquivos ou pastas, com subpastas).

    Um arquivo passado diretamente é sempre aceito. Dentro de pastas entram só as
    extensões conhecidas; arquivos e pastas ocultos e o ``LEIAME.md`` são ignorados.
    """
    exts = DEFAULT_EXTS | {_norm_ext(e) for e in extra_exts}
    found: List[Path] = []
    for item in inputs:
        path = Path(item).expanduser()
        if path.is_file():
            found.append(path)
        elif path.is_dir():
            for sub in sorted(path.rglob("*")):
                relative = sub.relative_to(path)
                if any(part.startswith(".") for part in relative.parts):
                    continue
                if sub.name.lower() in IGNORED_NAMES:
                    continue
                if sub.is_file() and sub.suffix.lower() in exts:
                    found.append(sub)
        else:
            raise FileNotFoundError(f"Não encontrei o arquivo ou a pasta: {item}")
    # Remove repetidos sem mudar a ordem.
    seen = set()
    unique = []
    for path in found:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def needs_extraction(path: Path) -> bool:
    """PDF, EPUB e HTML precisam ser convertidos em texto antes de tokenizar."""
    return path.suffix.lower() in (PDF_EXTS | EPUB_EXTS | HTML_EXTS)


def extract_text(path: Path, pdf_raw: bool = False) -> Tuple[str, Dict[str, Any]]:
    """Converte um PDF, EPUB ou HTML em texto.

    Devolve ``(texto, info)``. Para PDF, ``info`` traz ``pages`` (total de páginas)
    e ``empty_pages`` (páginas sem texto, sinal de PDF escaneado). Com
    ``pdf_raw=True`` o texto do PDF sai como está, sem a limpeza de ``clean_pdf_pages``.
    """
    ext = path.suffix.lower()
    if ext in PDF_EXTS:
        pages = read_pdf_pages(path)
        text = "\n".join(page.strip("\n") for page in pages) + "\n" if pdf_raw else clean_pdf_pages(pages)
        return text, {"pages": len(pages), "empty_pages": sum(1 for page in pages if len(page.strip()) < 20)}
    if ext in EPUB_EXTS:
        return "".join(_iter_epub(path)), {}
    if ext in HTML_EXTS:
        return html_to_text(_read_all(path)), {}
    return _read_all(path), {}


def has_records(path: Path) -> bool:
    """Arquivos .json e .jsonl guardam vários documentos: um por registro."""
    return path.suffix.lower() in RECORD_EXTS


def iter_documents(path: Path) -> Iterator[Tuple[str, bool]]:
    """Devolve o texto de um arquivo em pedaços ``(texto, termina_um_documento)``.

    Um livro é um documento só, entregue em pedaços que terminam em fim de linha:
    quem lê fecha o documento no fim do arquivo. Em um arquivo de registros cada
    registro é um documento inteiro.
    """
    if has_records(path):
        for text in iter_file_texts(path):
            yield text, True
    elif needs_extraction(path):
        yield extract_text(path)[0], False
    else:
        for piece in _iter_plain(path):
            yield piece, False


def iter_text(path: Path) -> Iterator[str]:
    """Devolve só o texto de um arquivo, em pedaços."""
    for piece, ends_document in iter_documents(path):
        yield piece + "\n" if ends_document else piece


# ------------------------------------------------------------------ texto puro


def detect_encoding(path: Path) -> str:
    """UTF-8 quando o arquivo é UTF-8 válido; senão Windows-1252 (Latin-1).

    Textos antigos em português costumam estar em Latin-1. Lidos como UTF-8, os
    acentos virariam "�" e o modelo aprenderia lixo.
    """
    with open(path, "rb") as handle:
        head = handle.read(4)
        if head.startswith(codecs.BOM_UTF8):
            return "utf-8-sig"
        if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return "utf-16"
        handle.seek(0)
        decoder = codecs.getincrementaldecoder("utf-8")()
        try:
            while True:
                block = handle.read(1 << 20)
                if not block:
                    decoder.decode(b"", final=True)
                    return "utf-8"
                decoder.decode(block)
        except UnicodeDecodeError:
            return "cp1252"


def _iter_plain(path: Path) -> Iterator[str]:
    encoding = detect_encoding(path)
    if encoding != "utf-16":
        with open(path, "rb") as handle:
            if b"\x00" in handle.read(1 << 16):
                raise ValueError(
                    f"{path} parece ser um arquivo binário, não texto. "
                    "Converta para .txt antes (ou tire o arquivo da pasta)."
                )
    # newline=None converte \r\n e \r em \n.
    with open(path, "r", encoding=encoding, errors="replace", newline=None) as handle:
        while True:
            piece = handle.read(_PIECE_CHARS)
            if not piece:
                break
            # Completa a linha, para nenhuma palavra ficar cortada entre dois pedaços.
            yield piece + handle.readline()


def _read_all(path: Path) -> str:
    return "".join(_iter_plain(path))


# ------------------------------------------------------------------------ HTML

_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "blockquote", "section", "article", "pre", "table", "ul", "ol", "dd", "dt", "hr",
}  # fmt: skip
_SKIP_TAGS = {"script", "style", "head", "title", "noscript", "template", "svg"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):  # noqa: D401, ANN001
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):  # noqa: ANN001
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):  # noqa: ANN001
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):  # noqa: ANN001
        if self._skip_depth == 0:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """Tira as tags de um HTML e devolve só o texto, um parágrafo por bloco."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = [" ".join(line.split()) for line in "".join(parser.parts).split("\n")]
    out: List[str] = []
    for line in lines:
        # Junta linhas vazias repetidas em uma só.
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip() + "\n"


# ------------------------------------------------------------------------ EPUB


def _iter_epub(path: Path) -> Iterator[str]:
    """Um EPUB é um zip de páginas XHTML; a ordem de leitura está no arquivo .opf."""
    with zipfile.ZipFile(path) as archive:
        for name in _epub_reading_order(archive):
            raw = archive.read(name)
            try:
                html = raw.decode("utf-8")
            except UnicodeDecodeError:
                html = raw.decode("cp1252", errors="replace")
            text = html_to_text(html)
            if text.strip():
                yield text + "\n"


def _epub_reading_order(archive: zipfile.ZipFile) -> List[str]:
    names = set(archive.namelist())
    try:
        container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
        opf_path = next(el.attrib["full-path"] for el in container.iter() if el.tag.endswith("rootfile"))
        opf = ElementTree.fromstring(archive.read(opf_path))
        base = posixpath.dirname(opf_path)
        manifest = {
            el.attrib["id"]: el.attrib["href"]
            for el in opf.iter()
            if el.tag.endswith("}item") or el.tag == "item"
        }
        ordered = []
        for el in opf.iter():
            if el.tag.endswith("}itemref") or el.tag == "itemref":
                href = manifest.get(el.attrib.get("idref", ""))
                if href:
                    full = posixpath.normpath(posixpath.join(base, href.split("#")[0]))
                    if full in names:
                        ordered.append(full)
        if ordered:
            return ordered
    except (KeyError, StopIteration, ElementTree.ParseError):
        pass
    # EPUB fora do padrão: usa as páginas em ordem alfabética.
    return sorted(n for n in names if Path(n).suffix.lower() in HTML_EXTS)


# ------------------------------------------------------------------------- PDF

_CHAR_FIXES = str.maketrans({
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",  # ligaduras tipográficas
    "\u00ad": "",  # hífen invisível
    "\u2010": "-", "\u2011": "-",  # variantes tipográficas do hífen
    "\u00a0": " ",  # espaço que não quebra linha
    "\u200b": "",  # espaço de largura zero
    "\ufeff": "",
})  # fmt: skip
_PAGE_NUMBER = re.compile(r"^\W*(?:p[áa]g(?:ina)?\.?\s*)?\d{1,4}(?:\s*(?:/|de)\s*\d{1,4})?\W*$", re.IGNORECASE)
_SOFT_HYPHEN_END = re.compile("[\u00ad\u2010\u2011]\\s*$")
_HYPHEN_END = re.compile(r"[^\W\d_]-$")  # letra seguida de hífen no fim da linha
_WORD = re.compile(r"[^\W\d_]+")
_COMPOUND = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)+")  # "guarda-chuva", "disse-me"
# Pronomes que se ligam ao verbo com hífen ("levantou-se", "disse-lhe", "amá-la", "fizeram-no").
_CLITICS = frozenset("me te se lhe lhes nos vos o a os as".split())
_CLITICS_AFTER_VOWEL = frozenset("lo la los las".split())  # o verbo perde o r/s/z final: "vendê-lo"
_CLITICS_AFTER_NASAL = frozenset("no na nas".split())  # depois de som nasal: "deram-na"
_VERB_ENDINGS = ("ou", "eu", "iu", "am", "em", "ar", "er", "ir", "ava", "ia", "ndo", "ei", "sse", "á", "ê", "ô")
_SENTENCE_END = (".", "!", "?", ":", ";", "…", '"', "”", "»", ")")
_PARAGRAPH_START = "—–-\"“«(0123456789"


def read_pdf_pages(path: Path) -> List[str]:
    """O texto de cada página de um PDF (string vazia quando a página não tem texto)."""
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise RuntimeError(
            f"Para ler {path.name} instale o leitor de PDF:  pip install pypdf\n"
            "Ou converta o PDF para .txt e coloque o .txt na pasta."
        ) from error
    logging.getLogger("pypdf").setLevel(logging.ERROR)  # o pypdf avisa de cada detalhe fora do padrão
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception:  # noqa: BLE001 - falta de biblioteca de criptografia cai aqui
            unlocked = 0
        if not unlocked:
            raise ValueError(f"{path.name} é protegido por senha. Remova a senha antes de usar.")
    pages: List[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - uma página defeituosa não deve derrubar o arquivo todo
            pages.append("")
    return pages


def clean_pdf_pages(pages: Sequence[str]) -> str:
    """Transforma as páginas de um PDF em texto corrido.

    Um PDF guarda a posição das letras na folha, não o texto. Ao extrair, vêm junto
    coisas que não são conteúdo e que o modelo aprenderia a imitar:

    - número de página e cabeçalho/rodapé repetidos em toda folha (removidos);
    - quebra no fim de cada linha da folha (as linhas voltam a formar parágrafos);
    - palavra dividida com hífen no fim da linha ("exem-" + "plo" vira "exemplo"),
      sem estragar os hífens de verdade ("levantou-" + "se" continua "levantou-se").
    """
    page_lines: List[List[str]] = []
    for page in pages:
        lines = []
        for line in page.splitlines():
            # Hífen invisível (ou tipográfico) no fim da linha é palavra dividida: vira
            # hífen comum, e a regra de junção mais abaixo cuida dele.
            line = _SOFT_HYPHEN_END.sub("-", line)
            lines.append(" ".join(line.translate(_CHAR_FIXES).split()))
        page_lines.append(_trim(lines))

    for _ in range(2):  # duas rodadas pegam cabeçalho de duas linhas (título + número)
        for top in (True, False):
            _strip_page_numbers(page_lines, top)
            _strip_repeated(page_lines, top)

    # As páginas são emendadas sem linha em branco: o parágrafo que começa em uma
    # folha e termina na outra volta a ser um só.
    lines = [line for page in page_lines for line in page]
    lengths = sorted(len(line) for line in lines if line)
    if not lengths:
        return ""
    width = lengths[int(0.9 * (len(lengths) - 1))]  # comprimento típico de uma linha cheia
    keeps_hyphen = _hyphen_judge(lines)

    paragraphs: List[str] = []
    buffer = ""
    glue = ""  # como emendar a próxima linha: "" (com espaço), "junta" ou "mantém" o hífen
    for index, line in enumerate(lines):
        if not line:
            if buffer:
                paragraphs.append(buffer)
                buffer = ""
            if paragraphs and paragraphs[-1]:
                paragraphs.append("")  # preserva uma linha em branco do original
            glue = ""
            continue
        if not buffer:
            buffer = line
        elif glue == "junta":
            buffer = buffer[:-1] + line
        elif glue == "mantém":
            buffer = buffer + line
        else:
            buffer = buffer + " " + line
        following = lines[index + 1] if index + 1 < len(lines) else ""
        glue = ""
        if following[:1].islower() and _HYPHEN_END.search(line):
            glue = "mantém" if keeps_hyphen(line, following) else "junta"
            continue
        # O parágrafo acaba em uma linha bem mais curta que as outras, ou em uma linha
        # um pouco curta que fecha a frase e é seguida de começo de frase.
        short = len(line) < 0.7 * width
        closes = (
            line.endswith(_SENTENCE_END)
            and len(line) < 0.92 * width
            and (not following or following[0].isupper() or following[0] in _PARAGRAPH_START)
        )
        if short or closes:
            paragraphs.append(buffer)
            buffer = ""
    if buffer:
        paragraphs.append(buffer)
    while paragraphs and not paragraphs[-1]:
        paragraphs.pop()
    return "\n".join(paragraphs) + "\n"


def _hyphen_judge(lines: Sequence[str]):
    """Devolve a função que decide se um hífen de fim de linha é de verdade.

    "exem-" + "plo" é uma palavra dividida pela diagramação: o hífen sai.
    "levantou-" + "se" e "guarda-" + "chuva" têm hífen de verdade: ele fica.
    Sem dicionário, a pista é o próprio documento: as palavras e os compostos que
    aparecem inteiros em outras linhas.
    """
    words: Counter = Counter()
    compounds = set()
    hyphen_lines = 0
    text_lines = 0
    previous_ended_in_hyphen = False
    for line in lines:
        if not line:
            previous_ended_in_hyphen = False
            continue
        text_lines += 1
        ends_in_hyphen = bool(_HYPHEN_END.search(line))
        hyphen_lines += ends_in_hyphen
        tokens = _WORD.findall(line)
        # Os pedaços de palavra cortada (fim desta linha, começo da seguinte) não contam.
        whole = tokens[(1 if previous_ended_in_hyphen else 0) : (len(tokens) - 1 if ends_in_hyphen else len(tokens))]
        words.update(token.lower() for token in whole)
        compounds.update(match.lower() for match in _COMPOUND.findall(line))
        previous_ended_in_hyphen = ends_in_hyphen
    # Documento que divide palavras tem hífen no fim de muitas linhas. Quando são
    # raros, as linhas só quebram em hífens que já existiam.
    divides_words = text_lines > 0 and hyphen_lines / text_lines >= 0.03

    def keeps_hyphen(line: str, following: str) -> bool:
        before = _WORD.findall(line[:-1])
        after = _WORD.match(following)
        if not before or after is None:
            return True
        first, second = before[-1].lower(), after.group().lower()
        if first + second in words:
            return False  # a palavra inteira aparece em outro lugar: era só divisão
        if f"{first}-{second}" in compounds:
            return True  # o composto aparece com hífen em outro lugar
        if second in _CLITICS_AFTER_VOWEL:
            return first.endswith(("á", "ê", "ô", "i", "í"))
        if second in _CLITICS_AFTER_NASAL:
            return first.endswith(("m", "ão", "õe", "ãe"))
        if second in _CLITICS:
            # "levantou-" + "se" sim; "rapidamen-" + "te" não: o que vem antes do
            # pronome precisa ser uma palavra de verdade, ou ter cara de verbo.
            return not first.endswith("n") and (first in words or first.endswith(_VERB_ENDINGS))
        return not divides_words

    return keeps_hyphen


def _trim(lines: List[str]) -> List[str]:
    """Tira as linhas vazias do começo e do fim."""
    start, end = 0, len(lines)
    while start < end and not lines[start]:
        start += 1
    while end > start and not lines[end - 1]:
        end -= 1
    return lines[start:end]


def _strip_page_numbers(page_lines: List[List[str]], top: bool) -> None:
    for index, lines in enumerate(page_lines):
        if lines and _PAGE_NUMBER.match(lines[0 if top else -1]):
            page_lines[index] = _trim(lines[1:] if top else lines[:-1])


def _strip_repeated(page_lines: List[List[str]], top: bool) -> None:
    """Remove a primeira (ou última) linha quando ela se repete em várias páginas."""
    with_text = [lines for lines in page_lines if lines]
    if len(with_text) < 3:
        return
    counts = Counter(_line_key(lines[0 if top else -1]) for lines in with_text)
    threshold = max(3, len(with_text) // 100)
    repeated = {key for key, count in counts.items() if key and count >= threshold}
    if not repeated:
        return
    for index, lines in enumerate(page_lines):
        if lines and _line_key(lines[0 if top else -1]) in repeated:
            page_lines[index] = _trim(lines[1:] if top else lines[:-1])


def _line_key(line: str) -> str:
    """Forma comparável de uma linha: sem maiúsculas e com os números trocados por '#'.

    "Dom Casmurro 37" e "Dom Casmurro 38" são o mesmo cabeçalho.
    """
    return re.sub(r"\d+", "#", line.lower()).strip()


def _norm_ext(ext: str) -> str:
    ext = ext.strip().lower()
    return ext if ext.startswith(".") else "." + ext
