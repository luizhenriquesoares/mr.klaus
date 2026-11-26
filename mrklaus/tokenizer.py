"""Tokenizer BPE (Byte Pair Encoding) em nível de byte, escrito do zero.

A ideia: todo texto vira bytes UTF-8 (256 símbolos possíveis). O treino procura
o par de símbolos vizinhos mais frequente e cria um símbolo novo para ele; repete
até o vocabulário chegar ao tamanho pedido. Assim "ção" ou " que" viram um token
só, e qualquer texto (acentos, emojis, outro idioma) continua representável,
porque no pior caso ele cai de volta nos bytes.
"""

from __future__ import annotations

import codecs
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

EOT = "<|endoftext|>"  # separa um documento do outro

# Pré-tokenização: o texto é cortado em pedaços e o BPE nunca junta símbolos de
# pedaços diferentes. Isso mantém os tokens alinhados com palavras, números e
# pontuação, e deixa o treino rápido (cada pedaço distinto é processado uma vez).
# As alternativas cobrem todo caractere possível, então nada se perde.
SPLIT_PATTERN = (
    r" ?[^\W\d_]+"  # palavra (letras de qualquer alfabeto), com o espaço da frente
    r"| ?\d{1,3}"  # números, em grupos de até 3 dígitos
    r"| ?(?:[^\s\w]|_)+"  # pontuação e símbolos
    r"|\s+(?!\S)"  # espaços em branco, menos o último antes de uma palavra
    r"|\s+"  # o que sobrar de espaço em branco
)

_FORMAT = "mrklaus-bpe"
_CACHE_LIMIT = 1_000_000
Pair = Tuple[int, int]


class BPETokenizer:
    """Converte texto em ids de token e de volta.

    Ids 0..255 são os bytes crus, depois vêm as fusões aprendidas, e por último
    os tokens especiais (como ``<|endoftext|>``).
    """

    def __init__(
        self,
        merges: Sequence[Sequence[int]] = (),
        special_tokens: Sequence[str] = (EOT,),
        pattern: str = SPLIT_PATTERN,
        normalize: Optional[str] = "NFC",
    ) -> None:
        self.pattern = pattern
        self.normalize = normalize
        self.merges: List[Pair] = [(int(a), int(b)) for a, b in merges]
        self._regex = re.compile(pattern)
        # par -> id do token criado por aquela fusão (quanto menor, mais antiga)
        self._ranks: Dict[Pair, int] = {pair: 256 + i for i, pair in enumerate(self.merges)}
        if len(self._ranks) != len(self.merges):
            raise ValueError("A lista de fusões tem pares repetidos.")

        self._vocab: List[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            if a >= len(self._vocab) or b >= len(self._vocab):
                raise ValueError("Fusão inválida: usa um token que ainda não existe.")
            self._vocab.append(self._vocab[a] + self._vocab[b])

        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("Tokens especiais repetidos.")
        base = len(self._vocab)
        self.special_tokens: Dict[str, int] = {name: base + i for i, name in enumerate(special_tokens)}
        self._special_by_id: Dict[int, str] = {i: name for name, i in self.special_tokens.items()}
        self._special_regex = (
            re.compile("(" + "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)) + ")")
            if self.special_tokens
            else None
        )
        self._cache: Dict[str, Tuple[int, ...]] = {}

    # ------------------------------------------------------------------ básico

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) + len(self.special_tokens)

    @property
    def eot_id(self) -> Optional[int]:
        return self.special_tokens.get(EOT)

    def token_bytes(self, token_id: int) -> bytes:
        """Os bytes que um token representa."""
        if 0 <= token_id < len(self._vocab):
            return self._vocab[token_id]
        if token_id in self._special_by_id:
            return self._special_by_id[token_id].encode("utf-8")
        raise ValueError(f"Token fora do vocabulário: {token_id}")

    def _prepare(self, text: str) -> str:
        return unicodedata.normalize(self.normalize, text) if self.normalize else text

    # ---------------------------------------------------------------- codificar

    def encode(self, text: str, allow_special: bool = False) -> List[int]:
        """Texto -> lista de ids.

        Com ``allow_special=False`` (padrão) um ``<|endoftext|>`` escrito no texto é
        tratado como texto comum. Isso evita que um arquivo qualquer consiga injetar
        tokens de controle.
        """
        text = self._prepare(text)
        if not allow_special or self._special_regex is None:
            return self._encode_ordinary(text)
        ids: List[int] = []
        for part in self._special_regex.split(text):
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            elif part:
                ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self, text: str) -> List[int]:
        ids: List[int] = []
        cache = self._cache
        for chunk in self._regex.findall(text):
            tokens = cache.get(chunk)
            if tokens is None:
                tokens = self._encode_chunk(chunk)
                if len(cache) < _CACHE_LIMIT:
                    cache[chunk] = tokens
            ids.extend(tokens)
        return ids

    def _encode_chunk(self, chunk: str) -> Tuple[int, ...]:
        """Aplica as fusões a um pedaço, sempre a mais antiga primeiro (como no treino)."""
        ids = list(chunk.encode("utf-8"))
        ranks = self._ranks
        while len(ids) >= 2:
            best_rank = None
            for pair in zip(ids, ids[1:]):
                rank = ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
            if best_rank is None:
                break
            ids = _merge(ids, self.merges[best_rank - 256], best_rank)
        return tuple(ids)

    # -------------------------------------------------------------- decodificar

    def decode_bytes(self, ids: Iterable[int], skip_special: bool = False) -> bytes:
        parts: List[bytes] = []
        n_plain = len(self._vocab)
        for token_id in ids:
            if 0 <= token_id < n_plain:
                parts.append(self._vocab[token_id])
            elif token_id in self._special_by_id:
                if not skip_special:
                    parts.append(self._special_by_id[token_id].encode("utf-8"))
            else:
                raise ValueError(f"Token fora do vocabulário: {token_id}")
        return b"".join(parts)

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Lista de ids -> texto. Bytes que não formam UTF-8 válido viram "�"."""
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")

    def stream_decoder(self, skip_special: bool = True) -> "StreamDecoder":
        return StreamDecoder(self, skip_special)

    # ------------------------------------------------------------------- treino

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = (EOT,),
        min_frequency: int = 2,
        max_unique_chunks: int = 400_000,
        pattern: str = SPLIT_PATTERN,
        normalize: Optional[str] = "NFC",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> "BPETokenizer":
        """Aprende as fusões a partir de um ou mais textos.

        ``vocab_size`` é o tamanho final desejado (256 bytes + fusões + especiais).
        Se o texto for pequeno demais para tantas fusões úteis, o vocabulário fica menor.
        """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size precisa ser pelo menos {256 + len(special_tokens)}.")
        regex = re.compile(pattern)
        counts: Counter = Counter()
        for text in texts:
            if normalize:
                text = unicodedata.normalize(normalize, text)
            counts.update(regex.findall(text))
        if len(counts) > max_unique_chunks:
            # Pedaços raríssimos quase não mudam as fusões, mas custam memória.
            counts = Counter(dict(counts.most_common(max_unique_chunks)))
        merges = learn_merges(counts, n_merges, min_frequency, progress)
        return cls(merges, special_tokens, pattern, normalize)

    # --------------------------------------------------------- salvar / carregar

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": _FORMAT,
            "version": 1,
            "pattern": self.pattern,
            "normalize": self.normalize,
            "merges": [list(pair) for pair in self.merges],
            "special_tokens": list(self.special_tokens),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BPETokenizer":
        if data.get("format") != _FORMAT:
            raise ValueError("Este arquivo não é um tokenizer do mr.klaus.")
        return cls(
            merges=data["merges"],
            special_tokens=data.get("special_tokens", [EOT]),
            pattern=data.get("pattern", SPLIT_PATTERN),
            normalize=data.get("normalize", "NFC"),
        )

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, BPETokenizer) and self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return f"BPETokenizer(vocab_size={self.vocab_size}, fusões={len(self.merges)})"


class StreamDecoder:
    """Decodifica um token por vez sem quebrar caracteres pela metade.

    Um caractere acentuado ocupa mais de um byte e pode estar dividido entre dois
    tokens. Este decodificador segura os bytes incompletos até o caractere fechar.
    """

    def __init__(self, tokenizer: BPETokenizer, skip_special: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special = skip_special
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_id: int) -> str:
        return self._decoder.decode(self._tokenizer.decode_bytes([token_id], self._skip_special))

    def flush(self) -> str:
        return self._decoder.decode(b"", final=True)


def learn_merges(
    chunk_counts: Dict[str, int],
    n_merges: int,
    min_frequency: int = 2,
    progress: Optional[Callable[[int, int], None]] = None,
) -> List[Pair]:
    """O algoritmo do BPE: devolve a lista de fusões, da primeira à última.

    Versão incremental. Em vez de recontar todos os pares a cada fusão, guarda:

    - ``stats``: quantas vezes cada par aparece no corpus;
    - ``where``: em quais pedaços cada par aparece;
    - um heap para achar o par mais frequente sem varrer tudo.

    A cada fusão só os pedaços que contêm aquele par são reescritos.
    """
    words: List[List[int]] = []
    freqs: List[int] = []
    for chunk, count in chunk_counts.items():
        data = chunk.encode("utf-8")
        if len(data) >= 2:
            words.append(list(data))
            freqs.append(count)

    stats: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)
    for index, word in enumerate(words):
        freq = freqs[index]
        for pair in zip(word, word[1:]):
            stats[pair] += freq
            where[pair].add(index)

    # Empates são resolvidos pelo menor par, então o resultado é sempre o mesmo.
    heap = [(-count, pair) for pair, count in stats.items()]
    heapq.heapify(heap)
    merges: List[Pair] = []

    while len(merges) < n_merges and heap:
        neg_count, pair = heapq.heappop(heap)
        current = stats.get(pair, 0)
        if current != -neg_count:
            # Entrada desatualizada: a contagem de um par só diminui depois que ele
            # entra no heap, então basta devolvê-lo com o valor de agora.
            if current > 0:
                heapq.heappush(heap, (-current, pair))
            continue
        if current < min_frequency:
            break

        new_id = 256 + len(merges)
        merges.append(pair)
        delta: Dict[Pair, int] = defaultdict(int)
        for index in where.pop(pair):
            word = words[index]
            freq = freqs[index]
            new_word = _merge(word, pair, new_id)
            old_pairs = list(zip(word, word[1:]))
            new_pairs = list(zip(new_word, new_word[1:]))
            for p in old_pairs:
                delta[p] -= freq
            for p in new_pairs:
                delta[p] += freq
            old_set, new_set = set(old_pairs), set(new_pairs)
            for p in old_set - new_set:
                if p != pair:
                    where[p].discard(index)
            for p in new_set - old_set:
                where[p].add(index)
            words[index] = new_word

        for p, change in delta.items():
            if change == 0:
                continue
            count = stats.get(p, 0) + change
            if count <= 0:
                stats.pop(p, None)
                where.pop(p, None)
            else:
                stats[p] = count
                if change > 0:
                    heapq.heappush(heap, (-count, p))

        if progress is not None:
            progress(len(merges), n_merges)

    return merges


def _merge(ids: List[int], pair: Pair, new_id: int) -> List[int]:
    """Troca toda ocorrência de ``pair`` em ``ids`` pelo token ``new_id``."""
    a, b = pair
    out: List[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
