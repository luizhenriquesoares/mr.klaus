"""Registros de conjuntos de dados em JSON: do arquivo ao texto de treino.

Conjuntos de dados para treinar modelos costumam vir em ``.json`` ou ``.jsonl``,
com um registro por conversa ou por par de pergunta e resposta, cada autor em um
formato. Este arquivo faz duas coisas:

- ``JsonObjectScanner`` acha os registros dentro de um arquivo sem carregá-lo
  inteiro, mesmo que ele tenha gigabytes, esteja cortado no meio (um download
  parcial) ou tenha trechos inválidos;
- ``iter_texts`` transforma cada registro em texto corrido, no formato
  "Pergunta: ... Resposta: ..." quando o registro é uma conversa, ou em uma
  ficha ("campo: valor") quando ele é feito só de campos curtos.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple, Union

RECORD_EXTS = {".jsonl", ".ndjson", ".json"}

# Rótulos escritos no texto de treino. O `mrklaus generate --qa` monta o prompt
# com os mesmos, para o modelo reconhecer o formato que viu no treino.
QUESTION_LABEL = "Pergunta:"
ANSWER_LABEL = "Resposta:"

# ---------------------------------------------------------------- achar registros

# Os únicos bytes que importam para saber onde um objeto começa e termina: chaves,
# aspas, barra invertida e quebra de linha. O resto é pulado pela busca, em C.
_MARKS = re.compile(rb'[{}"\\\n]')
_QUOTE, _BACKSLASH, _OPEN, _CLOSE, _NEWLINE = 0x22, 0x5C, 0x7B, 0x7D, 0x0A
_MAX_LEVEL = 16  # até onde descer dentro de invólucros gigantes


class JsonObjectScanner:
    """Acha os objetos JSON (``{...}``) mais externos de um fluxo de bytes.

    Serve para qualquer arrumação comum: um objeto por linha (JSONL), objetos
    colados um no outro, uma lista ``[{...}, {...}]`` ou objetos indentados em
    várias linhas. Só acompanha o que é preciso para achar as fronteiras (se está
    dentro de uma string e quantas chaves estão abertas) e entrega cada objeto ao
    ``json.loads``. O que não for JSON válido é contado em ``invalid`` e pulado, e
    um objeto cortado no fim do fluxo é descartado: um arquivo baixado pela
    metade rende todos os registros que chegaram inteiros.

    Um objeto maior que ``max_object_bytes`` não é tratado como registro, e sim
    como invólucro (``{"dados": [{...}, {...}]}``): a leitura desce um nível e
    passa a entregar os objetos de dentro dele, sem guardar o invólucro inteiro
    na memória.
    """

    def __init__(self, max_object_bytes: int = 8 << 20) -> None:
        self.max_object_bytes = max_object_bytes
        self.objects = 0  # objetos entregues
        self.invalid = 0  # trechos entre chaves que não eram JSON válido
        self.multiline = 0  # objetos que ocupavam mais de uma linha

    def scan(self, chunks: Iterable[bytes]) -> Iterator[Dict[str, Any]]:
        """Lê os blocos de bytes de ``chunks`` e devolve os objetos, um por vez."""
        source = iter(chunks)
        requeued: List[bytes] = []  # bytes a ler de novo, um nível abaixo
        depth = 0  # quantos objetos {...} estão abertos
        level = 1  # profundidade em que um objeto conta como registro
        in_string = False
        skip = -1  # posição, no bloco atual, de um byte protegido por barra invertida
        capturing = 0  # 0 = nada, 1 = um objeto, 2 = uma string solta, fora de qualquer objeto
        parts: List[bytes] = []  # o começo do trecho em captura, vindo de blocos anteriores
        held = 0  # quantos bytes há em parts

        while True:
            if requeued:
                chunk = requeued.pop()
            else:
                chunk = next(source, None)
                if chunk is None:
                    return
            begin = 0  # onde o trecho em captura começa (ou continua) neste bloco
            for match in _MARKS.finditer(chunk):
                at = match.start()
                if at == skip:
                    continue
                byte = chunk[at]
                if in_string:
                    if byte == _QUOTE:
                        in_string = False
                        if capturing == 2:
                            raw = b"".join(parts) + chunk[begin : at + 1]
                            capturing, parts, held = 0, [], 0
                            yield from self._scan_string(raw)
                    elif byte == _BACKSLASH:
                        skip = at + 1
                    elif byte == _NEWLINE and chunk[at + 1 : at + 2] == b"{":
                        # JSON válido não tem quebra de linha crua dentro de string. Se
                        # apareceu uma, seguida do começo de um objeto, alguma aspa ficou
                        # sem par lá atrás: recomeça daqui e perde só o registro quebrado.
                        self.invalid += 1
                        in_string, depth, level = False, 0, 1
                        capturing, parts, held = 0, [], 0
                elif byte == _QUOTE:
                    in_string = True
                    if depth == 0 and capturing == 0:
                        capturing, begin, parts, held = 2, at, [], 0
                elif byte == _OPEN:
                    depth += 1
                    if depth == level and capturing == 0:
                        capturing, begin, parts, held = 1, at, [], 0
                elif byte == _CLOSE and depth > 0:
                    if capturing == 1 and depth == level:
                        raw = b"".join(parts) + chunk[begin : at + 1]
                        capturing, parts, held = 0, [], 0
                        value = self._parse(raw)
                        if value is not None:
                            yield value
                    depth -= 1
                    if depth == 0:
                        level = 1
            # A barra invertida no último byte protege o primeiro byte do próximo bloco.
            skip = 0 if skip == len(chunk) else -1
            if capturing:
                parts.append(chunk[begin:])
                held += len(chunk) - begin
                if held > self.max_object_bytes:
                    if capturing == 2 or level >= _MAX_LEVEL:
                        # Não é registro nem invólucro que valha descer: ignora até fechar.
                        if capturing == 1:
                            level = 1 << 30
                        capturing, parts, held = 0, [], 0
                    else:
                        # Volta ao começo do objeto e lê de novo, agora procurando os
                        # objetos de dentro dele.
                        requeued.append(b"".join(parts))
                        capturing, parts, held = 0, [], 0
                        depth, in_string, skip = level - 1, False, -1
                        level += 1

    def _parse(self, raw: bytes) -> Optional[Dict[str, Any]]:
        try:
            # strict=False aceita quebras de linha cruas dentro de strings, um
            # defeito comum em arquivos gerados por script.
            value = json.loads(raw.decode("utf-8", errors="replace"), strict=False)
        except (ValueError, RecursionError):
            self.invalid += 1
            return None
        if not isinstance(value, dict):
            return None
        self.objects += 1
        if b"\n" in raw:
            self.multiline += 1
        return value

    def _scan_string(self, raw: bytes) -> Iterator[Dict[str, Any]]:
        """Uma string solta pode ser um registro guardado como texto ("{\\"a\\": 1}")."""
        if b"{" not in raw:
            return
        try:
            text = json.loads(raw.decode("utf-8", errors="replace"), strict=False)
        except (ValueError, RecursionError):
            return
        if isinstance(text, str) and "{" in text:
            yield from self.scan([text.encode("utf-8", errors="replace")])


# ------------------------------------------------------------- registro -> texto

_TURN_LISTS = ("conversations", "messages", "conversation", "dialogue", "dialog", "turns")
_ROLE_KEYS = ("from", "role", "speaker", "author")
_TURN_TEXT_KEYS = ("value", "content", "text", "message")
_ASKING_ROLES = frozenset({"human", "user", "question", "prompter", "instruction", "input", "customer"})
_ANSWERING_ROLES = frozenset(
    {"gpt", "assistant", "bot", "model", "answer", "chatgpt", "ai", "output", "response"}
)

_QUESTION_KEYS = ("instruction", "question", "prompt", "query", "input", "user", "human")
_CONTEXT_KEYS = ("input", "context")
_ANSWER_KEYS = ("output", "response", "answer", "completion", "assistant", "gpt", "reply")
_TEXT_KEYS = ("text", "content", "page_content", "body", "document", "passage", "chunk")
_TITLE_KEYS = ("title", "heading", "topic", "subject")
# Campos que descrevem o registro em vez de fazer parte do texto. As instruções
# de sistema entram aqui: repetidas em todo registro, só gastariam o contexto.
_SKIPPED_KEYS = frozenset(
    {
        "metadata", "meta", "id", "uuid", "url", "source", "license", "hash", "timestamp", "date",
        "created_at", "updated_at", "tags", "system", "system_prompt", "language", "lang", "split",
    }
)  # fmt: skip

_SURROGATES = re.compile("[\ud800-\udfff]")
_LOOSE_MIN_CHARS = 200  # um registro de formato desconhecido precisa ter pelo menos isto de texto
_LOOSE_MIN_LEAF = 100  # e pelo menos um campo com cara de texto corrido
# Uma ficha é um registro só de campos curtos: {"incident": ..., "year": 2022, "category": ...}.
# Nela o nome do sistema, a data e as etiquetas são informação, não descrição do registro.
_CARD_SKIPPED_KEYS = _SKIPPED_KEYS - {"system", "date", "tags"}
_CARD_PHRASE_WORDS = 2  # algum campo precisa ter mais de uma palavra: só siglas e números é tabela
_CARD_MIN_CHARS = 40
_CARD_MAX_DEPTH = 3  # até onde os objetos de dentro entram na ficha
_CARD_TAG_CHARS = 30  # itens de lista até este tamanho, sem espaço, ficam na mesma linha


def iter_texts(value: Any) -> Iterator[str]:
    """Os textos de treino guardados em um valor JSON já lido.

    ``value`` pode ser um registro, uma lista de registros ou um invólucro com os
    registros em algum campo. Formatos reconhecidos, com maiúsculas ou não nos
    nomes dos campos:

    - conversa: ``{"conversations": [{"from": "human", "value": ...}, ...]}`` e
      ``{"messages": [{"role": "user", "content": ...}, ...]}``;
    - pergunta e resposta: ``instruction``/``input``/``output``, ``question``/
      ``answer``, ``prompt``/``response``, ``user``/``assistant`` e parecidos;
    - texto corrido: ``text``, ``content`` e parecidos, com o título se houver.

    Um registro de formato desconhecido ainda rende texto quando tem algum campo
    com cara de texto corrido: os campos são emendados na ordem em que aparecem.
    Se ele é feito só de campos curtos (um incidente, o ano e a categoria, ou um
    sistema e uma lista de passos), vira uma ficha: uma linha "campo: valor" por
    campo, desde que algum deles tenha mais de uma palavra.
    """
    found = False
    for text in _iter_texts(value):
        found = True
        yield text
    if not found:
        yield from _iter_cards(value)


def _iter_texts(value: Any) -> Iterator[str]:
    """Os textos corridos de ``value``, sem a saída de emergência das fichas."""
    if isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                yield from _iter_texts(item)
        return
    if not isinstance(value, dict):
        return
    text = _known_format(value)
    if text is not None:
        if text:
            yield text
        return
    inner: List[str] = []
    for key, item in value.items():
        if isinstance(item, (dict, list)) and str(key).lower() not in _SKIPPED_KEYS:
            inner.extend(_iter_texts(item))
    # Com registros dentro, o valor é um invólucro: o texto solto dele (uma
    # apresentação, por exemplo) vira um documento à parte. Sem registros dentro,
    # o valor inteiro é um documento só.
    text = _loose_text(value, deep=not inner)
    if text:
        yield text
    yield from inner


def format_question(question: str) -> str:
    """O começo de um registro de pergunta e resposta, à espera da resposta."""
    return f"{QUESTION_LABEL} {question.strip()}\n\n{ANSWER_LABEL}"


def iter_file_texts(path: Union[str, Path], scanner: Optional[JsonObjectScanner] = None) -> Iterator[str]:
    """Os textos de treino de um arquivo ``.json`` ou ``.jsonl``, um por registro."""
    scanner = scanner or JsonObjectScanner()
    with open(path, "rb") as handle:
        for value in scanner.scan(iter(lambda: handle.read(1 << 20), b"")):
            yield from iter_texts(value)


def describe_keys(value: Any, limit: int = 12) -> str:
    """Os nomes dos campos de um registro, para explicar por que ele não foi aproveitado."""
    if not isinstance(value, dict):
        return type(value).__name__
    names = [str(key) for key in list(value)[:limit]]
    return ", ".join(names) + (", ..." if len(value) > limit else "")


def _known_format(record: Dict[str, Any]) -> Optional[str]:
    """O texto de um registro em formato conhecido; ``None`` se o formato é outro.

    Devolve "" para um registro reconhecido que não tem o que aproveitar (uma
    conversa sem resposta, por exemplo).
    """
    keys = {str(key).lower(): item for key, item in record.items()}
    for name in _TURN_LISTS:
        turns = keys.get(name)
        if isinstance(turns, list) and turns and all(isinstance(turn, dict) for turn in turns):
            return _conversation(turns)

    question_key, question = _first_text(keys, _QUESTION_KEYS)
    _, answer = _first_text(keys, _ANSWER_KEYS)
    if question and answer:
        _, context = _first_text(keys, [name for name in _CONTEXT_KEYS if name != question_key])
        if context and context != question:
            question = f"{question}\n\n{context}"
        return f"{QUESTION_LABEL} {question}\n\n{ANSWER_LABEL} {answer}"

    _, text = _first_text(keys, _TEXT_KEYS)
    if text:
        _, title = _first_text(keys, _TITLE_KEYS)
        if title and len(title) <= 200 and not text.startswith(title):
            return f"{title}\n\n{text}"
        return text
    return None


def _conversation(turns: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    answered = False
    for turn in turns:
        keys = {str(key).lower(): item for key, item in turn.items()}
        _, role = _first_text(keys, _ROLE_KEYS)
        _, text = _first_text(keys, _TURN_TEXT_KEYS)
        role = role.lower()
        if not text:
            continue
        if role in _ASKING_ROLES:
            lines.append(f"{QUESTION_LABEL} {text}")
        elif role in _ANSWERING_ROLES:
            lines.append(f"{ANSWER_LABEL} {text}")
            answered = True
        # As instruções de sistema e os papéis desconhecidos (ferramentas) ficam de fora.
    return "\n\n".join(lines) if answered else ""


def _loose_text(record: Dict[str, Any], deep: bool = True) -> str:
    """Emenda os campos de texto de um registro de formato desconhecido.

    Com ``deep=False`` ficam de fora os objetos de dentro dele (que já renderam
    os próprios documentos).
    """
    leaves: List[str] = []

    def walk(value: Any, top: bool = False) -> None:
        if isinstance(value, str):
            text = _clean(value)
            # Uma palavra solta ("expert", "web-security") é etiqueta, não texto.
            if text and (len(text) >= 40 or " " in text or "\n" in text):
                leaves.append(text)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict) and (deep or top):
            for key, item in value.items():
                if str(key).lower() not in _SKIPPED_KEYS:
                    walk(item)

    walk(record, top=True)
    if not leaves or max(map(len, leaves)) < _LOOSE_MIN_LEAF or sum(map(len, leaves)) < _LOOSE_MIN_CHARS:
        return ""
    return "\n\n".join(leaves)


def _iter_cards(value: Any) -> Iterator[str]:
    """As fichas de um valor que não rendeu texto corrido: uma por registro."""
    if isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                yield from _iter_cards(item)
        return
    # Um formato conhecido sem o que aproveitar (uma conversa sem resposta) fica de fora.
    if not isinstance(value, dict) or _known_format(value) is not None:
        return
    fields = {key: item for key, item in value.items() if str(key).lower() not in _CARD_SKIPPED_KEYS}
    if not any(isinstance(item, str) and item.strip() for item in fields.values()):
        # Sem texto próprio, o valor é só um invólucro: {"exemplos": [{...}, {...}]}.
        for item in fields.values():
            if isinstance(item, (dict, list)):
                yield from _iter_cards(item)
        return
    card = _card(fields)
    if card:
        yield card


def _card(fields: Dict[str, Any]) -> str:
    """Um registro de campos curtos escrito como ficha; "" se ele é só siglas e números."""
    lines: List[str] = []
    phrases = 0

    def scalar(value: Any) -> str:
        nonlocal phrases
        if isinstance(value, str):
            text = _clean(value)
            if len(text.split()) >= _CARD_PHRASE_WORDS:
                phrases += 1
            return text
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        return ""

    def item_text(item: Any) -> str:
        """Um item de lista: um valor simples, ou um objeto pequeno em uma linha só."""
        if not isinstance(item, dict):
            return scalar(item)
        if _known_format(item) is not None:
            return ""
        parts = []
        for key, value in item.items():
            text = scalar(value) if str(key).lower() not in _CARD_SKIPPED_KEYS else ""
            if text:
                parts.append(f"{_label(key)}: {text}")
        return "; ".join(parts)

    def add(label: str, value: Any, depth: int) -> None:
        if isinstance(value, dict):
            if depth < _CARD_MAX_DEPTH and _known_format(value) is None:
                for key, item in value.items():
                    if str(key).lower() not in _CARD_SKIPPED_KEYS:
                        add(f"{label} {_label(key)}".strip(), item, depth + 1)
        elif isinstance(value, list):
            items = [text for text in map(item_text, value) if text]
            if items and all(" " not in text and len(text) <= _CARD_TAG_CHARS for text in items):
                lines.append(f"{label}: {', '.join(items)}")
            elif items:
                lines.append(f"{label}:")
                lines.extend(f"- {text}" for text in items)
        else:
            text = scalar(value)
            if text:
                lines.append(f"{label}:\n{text}" if "\n" in text else f"{label}: {text}")

    for key, item in fields.items():
        add(_label(key), item, 1)
    card = "\n".join(lines)
    if not phrases or len(lines) < 2 or len(card) < _CARD_MIN_CHARS:
        return ""
    return card


def _label(key: Any) -> str:
    """O nome de um campo como se lê: "hardening_steps" vira "hardening steps"."""
    return re.sub(r"[_\s]+", " ", str(key)).strip()


def _first_text(keys: Dict[str, Any], names: Iterable[str]) -> Tuple[str, str]:
    """O primeiro dos campos ``names`` que tem texto: devolve (nome do campo, texto)."""
    for name in names:
        text = _as_text(keys.get(name))
        if text:
            return name, text
    return "", ""


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return _clean(value)
    if isinstance(value, list):
        # Conteúdo em partes: [{"type": "text", "text": "..."}, ...]
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return _clean("\n".join(parts))
    return ""


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    # Metade de um par de substitutos ("\ud83d" sem o resto) não tem como virar UTF-8.
    return _SURROGATES.sub("�", text).strip()
