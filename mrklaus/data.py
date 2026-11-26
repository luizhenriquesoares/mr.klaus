"""Do texto cru ao lote de treino.

``prepare_dataset`` lê os arquivos, treina o tokenizer e grava os tokens em
``train.bin`` e ``val.bin`` (um número por token). ``TokenDataset`` abre esses
arquivos sem carregá-los inteiros na memória e sorteia os lotes.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .config import auto_vocab_size
from .readers import collect_files, extract_text, has_records, iter_documents, iter_text, needs_extraction
from .tokenizer import BPETokenizer
from .utils import Progress, format_count, format_decimal

META_FILE = "meta.json"
TOKENIZER_FILE = "tokenizer.json"
EXTRACTED_DIR = "texto_extraido"


def prepare_dataset(
    inputs: Sequence[str],
    out_dir: Union[str, Path],
    vocab_size: Union[int, str] = "auto",
    val_fraction: float = 0.05,
    tokenizer: Optional[BPETokenizer] = None,
    extra_exts: Sequence[str] = (),
    seed: int = 1337,
    tokenizer_max_mb: float = 300.0,
    pdf_raw: bool = False,
    workers: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Tokeniza os textos de ``inputs`` e grava o dataset em ``out_dir``.

    Passe ``tokenizer`` para reaproveitar um tokenizer já treinado (necessário para
    continuar o treino de um modelo existente com textos novos). ``pdf_raw`` desliga
    a limpeza do texto dos PDFs. ``workers`` é o número de processos usados para
    extrair PDFs em paralelo (padrão: um por núcleo, até 8).
    """
    say = print if verbose else (lambda *a, **k: None)
    out = Path(out_dir)
    originals = [f for f in collect_files(inputs, extra_exts) if out.resolve() not in f.resolve().parents]
    if not originals:
        raise FileNotFoundError(
            "Não achei nenhum arquivo de texto em: " + ", ".join(map(str, inputs)) + "\n"
            "Coloque arquivos .pdf, .txt, .md, .epub, .html ou .jsonl na pasta "
            "(ou use --ext para aceitar outras extensões de texto)."
        )
    if not 0.0 <= val_fraction < 0.5:
        raise ValueError("val_fraction precisa estar entre 0 e 0.5.")
    say(f"Arquivos encontrados: {len(originals)}")
    out.mkdir(parents=True, exist_ok=True)

    # 0) PDF, EPUB e HTML viram texto puro ---------------------------------------
    files, skipped = _extract_documents(originals, out / EXTRACTED_DIR, pdf_raw, workers, say, verbose)
    if not files:
        raise ValueError(
            "Nenhum dos arquivos tem texto aproveitável.\n"
            "PDF escaneado é imagem, não texto: precisa passar por OCR antes (veja o README)."
        )
    total_bytes = sum(f.stat().st_size for f in files)
    say(f"Texto para treinar: {format_decimal(total_bytes / 1e6, 2)} MB em {len(files)} arquivo(s)")

    # 1) Tokenizer -----------------------------------------------------------
    if tokenizer is None:
        if vocab_size == "auto":
            vocab_size = auto_vocab_size(total_bytes)
            say(f"Vocabulário escolhido pelo tamanho do corpus: {vocab_size} tokens")
        vocab_size = int(vocab_size)
        started = time.time()
        bar = Progress("Treinando o tokenizer", enabled=verbose)
        tokenizer = BPETokenizer.train(
            _texts_for_tokenizer(files, int(tokenizer_max_mb * 1e6)),
            vocab_size,
            progress=bar.update,
        )
        bar.close()
        say(f"Tokenizer pronto: {tokenizer.vocab_size} tokens em {format_decimal(time.time() - started)}s")
        if tokenizer.vocab_size < vocab_size:
            say(
                f"  (o texto só rendeu {tokenizer.vocab_size} tokens úteis dos {vocab_size} pedidos; "
                "isso é normal em corpus pequeno)"
            )
    else:
        say(f"Usando o tokenizer existente ({tokenizer.vocab_size} tokens)")
    tokenizer.save(out / TOKENIZER_FILE)
    eot = tokenizer.eot_id

    # 2) Codifica tudo em um arquivo só ---------------------------------------
    dtype = np.uint16 if tokenizer.vocab_size <= 65536 else np.uint32
    all_path = out / "all.bin.tmp"
    n_tokens = 0
    n_chars = 0
    n_documents = 0
    without_records: List[Path] = []
    bar = Progress("Convertendo texto em tokens", enabled=verbose)
    done_bytes = 0
    with open(all_path, "wb") as handle:
        for path in files:
            open_document = False  # há texto escrito desde o último marcador de fim
            documents_before = n_documents
            size = path.stat().st_size
            read = 0
            for piece, ends_document in iter_documents(path):
                ids = tokenizer.encode(piece)
                if ids:
                    np.asarray(ids, dtype=dtype).tofile(handle)
                    n_tokens += len(ids)
                    n_chars += len(piece)
                    open_document = True
                read += len(piece)
                bar.update(done_bytes + min(read, size), total_bytes)
                # Marca o fim de cada documento, para o modelo aprender onde um texto
                # acaba: uma vez por arquivo, ou por registro em arquivos de registros.
                if ends_document and open_document:
                    n_documents += 1
                    open_document = False
                    if eot is not None:
                        np.asarray([eot], dtype=dtype).tofile(handle)
                        n_tokens += 1
            if open_document:
                n_documents += 1
                if eot is not None:
                    np.asarray([eot], dtype=dtype).tofile(handle)
                    n_tokens += 1
            if has_records(path) and n_documents == documents_before:
                without_records.append(path)
            done_bytes += size
            bar.update(done_bytes, total_bytes)
    bar.close()
    for path in without_records[:10]:
        say(f"  Aviso: {path.name} não tem registros de texto em formato conhecido. Arquivo pulado.")
    if len(without_records) > 10:
        say(f"  ... e mais {len(without_records) - 10} arquivos sem registros de texto.")
    if n_tokens < 64:
        all_path.unlink()
        raise ValueError("Os arquivos têm texto de menos para treinar (menos de 64 tokens).")

    # 3) Separa treino e validação --------------------------------------------
    data = np.memmap(all_path, dtype=dtype, mode="r")
    val_ranges = _pick_val_ranges(n_tokens, val_fraction, seed)
    val_tokens = _write_split(data, val_ranges, out / "val.bin", keep_inside=True)
    train_tokens = _write_split(data, val_ranges, out / "train.bin", keep_inside=False)
    del data
    all_path.unlink()

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "dtype": np.dtype(dtype).name,
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "n_files": len(files),
        "n_documents": int(n_documents),
        "skipped_files": [str(f) for f in skipped + without_records],
        "n_chars": int(n_chars),
        "chars_per_token": round(n_chars / max(1, n_tokens), 3),
        "val_fraction": val_fraction,
        "seed": seed,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": [str(f) for f in originals[:200]],
    }
    (out / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    documents = f" em {format_count(n_documents)} documentos" if n_documents > len(files) else ""
    say(
        f"Dataset pronto em {out}/: {format_count(train_tokens)} tokens de treino{documents}, "
        f"{format_count(val_tokens)} de validação ({format_decimal(meta['chars_per_token'], 2)} caracteres por token)"
    )
    return meta


def _extract_one(job: Tuple[str, bool]) -> Tuple[str, Dict[str, Any], str]:
    """Roda em um processo separado: extrai o texto de um arquivo."""
    path, pdf_raw = job
    try:
        text, info = extract_text(Path(path), pdf_raw)
        return text, info, ""
    except Exception as error:  # noqa: BLE001 - um arquivo ruim não deve parar os outros
        return "", {}, f"{type(error).__name__}: {error}"


def _extract_documents(
    originals: List[Path],
    target_dir: Path,
    pdf_raw: bool,
    workers: Optional[int],
    say: Callable[..., None],
    verbose: bool,
) -> Tuple[List[Path], List[Path]]:
    """Converte PDFs, EPUBs e HTMLs em .txt dentro de ``target_dir``.

    Devolve ``(arquivos a ler, arquivos pulados)``. Os .txt ficam guardados para
    você conferir o que exatamente saiu de cada PDF: é isso que o modelo vai ler.
    """
    to_extract = [f for f in originals if needs_extraction(f)]
    if not to_extract:
        return list(originals), []
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("[0-9][0-9][0-9][0-9]_*.txt"):  # sobras de uma preparação anterior
        old.unlink()

    jobs = [(str(f), pdf_raw) for f in to_extract]
    n_workers = max(1, min(workers or os.cpu_count() or 1, 8, len(jobs)))
    bar = Progress(f"Extraindo texto de {len(jobs)} arquivo(s)", enabled=verbose)
    results: List[Tuple[str, Dict[str, Any], str]] = []
    if n_workers == 1:
        for index, job in enumerate(jobs):
            results.append(_extract_one(job))
            bar.update(index + 1, len(jobs))
    else:
        # "spawn" é o modo padrão do macOS; usar o mesmo em todo lugar evita surpresas.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=context) as pool:
            for index, result in enumerate(pool.map(_extract_one, jobs)):
                results.append(result)
                bar.update(index + 1, len(jobs))
    bar.close()

    converted: Dict[Path, Path] = {}
    skipped: List[Path] = []
    notes: List[str] = []
    total_pages = 0
    for index, (source, (text, info, error)) in enumerate(zip(to_extract, results)):
        pages = int(info.get("pages", 0))
        empty = int(info.get("empty_pages", 0))
        total_pages += pages
        if error:
            skipped.append(source)
            notes.append(f"{source.name}: não consegui ler ({error}). Arquivo pulado.")
            continue
        n_chars = len(text.strip())
        if pages and n_chars / pages < 50:
            skipped.append(source)
            notes.append(
                f"{source.name}: quase nenhum texto ({n_chars} caracteres em {pages} páginas). Parece ser um "
                "PDF escaneado (imagem das páginas), que precisa passar por OCR antes. Arquivo pulado."
            )
            continue
        if n_chars == 0:
            skipped.append(source)
            notes.append(f"{source.name}: não tem texto. Arquivo pulado.")
            continue
        if pages and empty > max(2, pages // 5):
            notes.append(f"{source.name}: {empty} de {pages} páginas não têm texto (talvez escaneadas).")
        target = target_dir / f"{index + 1:04d}_{source.stem}.txt"
        target.write_text(text, encoding="utf-8")
        converted[source] = target

    done = len(converted)
    detail = f", {total_pages} páginas de PDF" if total_pages else ""
    say(f"Texto extraído de {done} arquivo(s){detail}. Confira o resultado em {target_dir}/")
    for note in notes[:20]:
        say(f"  Aviso: {note}")
    if len(notes) > 20:
        say(f"  ... e mais {len(notes) - 20} avisos.")
    files = [converted.get(f, f) for f in originals if f not in skipped]
    return files, skipped


def _texts_for_tokenizer(files: List[Path], max_bytes: int) -> Iterator[str]:
    """Texto para treinar o tokenizer, limitado a ``max_bytes`` em corpus gigantes."""
    used = 0
    for path in files:
        for piece in iter_text(path):
            yield piece
            used += len(piece)
            if used >= max_bytes:
                return


def _pick_val_ranges(n_tokens: int, val_fraction: float, seed: int) -> List[Tuple[int, int]]:
    """Sorteia trechos contínuos espalhados pelo corpus para servir de validação.

    Tirar a validação só do final seria injusto quando o final é diferente do resto
    (outro livro, outro autor). Trechos espalhados representam o corpus inteiro.
    """
    target = int(n_tokens * val_fraction)
    if target <= 0:
        return []
    # Até 8 trechos, cada um com pelo menos ~2 mil tokens.
    count = max(1, min(8, target // 2048))
    segment = target // count
    cells = n_tokens // segment
    if cells <= count:
        return []
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(cells, size=count, replace=False))
    return [(int(c) * segment, (int(c) + 1) * segment) for c in chosen]


def _write_split(data: np.ndarray, val_ranges: List[Tuple[int, int]], path: Path, keep_inside: bool) -> int:
    """Grava em ``path`` os tokens de dentro (validação) ou de fora (treino) dos trechos."""
    written = 0
    with open(path, "wb") as handle:
        if keep_inside:
            spans = val_ranges
        else:
            spans = []
            cursor = 0
            for start, end in val_ranges:
                spans.append((cursor, start))
                cursor = end
            spans.append((cursor, len(data)))
        for start, end in spans:
            for offset in range(start, end, 1 << 24):  # copia em blocos de 16M tokens
                block = np.asarray(data[offset : min(end, offset + (1 << 24))])
                block.tofile(handle)
                written += len(block)
    return written


def load_meta(data_dir: Union[str, Path]) -> Dict[str, Any]:
    path = Path(data_dir) / META_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Não achei {path}. Rode primeiro:  mrklaus prepare --input SEUS_TEXTOS --out {data_dir}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def pick_start_ids(tokens: np.ndarray, tokenizer: BPETokenizer, max_tokens: int = 20_000_000) -> List[int]:
    """Escolhe de onde o modelo começa a escrever quando ninguém dá um começo.

    O modelo só continua bem um contexto que viu muitas vezes no treino. O
    marcador de fim de documento parece o ponto de partida natural, mas em um
    corpus de um livro só ele aparece uma única vez, e partir dele dá lixo (o
    modelo nunca viu o que vem depois). Por isso a escolha olha para os dados:

    1. o marcador de fim de documento, quando o corpus é feito de muitos
       documentos curtos (registros de pergunta e resposta, por exemplo): o
       modelo começa um documento novo, do início;
    2. a quebra de linha mais comum (o começo de uma linha ou parágrafo);
    3. sem quebras de linha, o marcador de fim de documento, se houver vários;
    4. sem nenhum dos dois, o token mais comum do corpus.
    """
    tokens = tokens[:max_tokens]
    counts = np.zeros(tokenizer.vocab_size, dtype=np.int64)
    for offset in range(0, len(tokens), 1 << 22):  # em blocos, para não carregar o arquivo inteiro
        block = np.asarray(tokens[offset : offset + (1 << 22)])
        counts += np.bincount(block, minlength=len(counts))[: len(counts)]
    eot = tokenizer.eot_id
    # "Muitos documentos curtos": pelo menos 64, e em média um a cada 5 mil tokens.
    if eot is not None and counts[eot] >= max(64, len(tokens) // 5_000):
        return [int(eot)]
    # "Muitas vezes": pelo menos 16, e pelo menos uma a cada 10 mil tokens.
    enough = max(16, len(tokens) // 10_000)

    def is_line_break(token_id: int) -> bool:
        text = tokenizer.token_bytes(token_id)
        return b"\n" in text and not text.strip()

    candidates = [i for i in range(tokenizer.vocab_size) if is_line_break(i)]
    line_break = max(candidates, key=lambda i: counts[i], default=None)
    for candidate in (line_break, eot):
        if candidate is not None and counts[candidate] >= enough:
            return [int(candidate)]
    if counts.any():
        return [int(counts.argmax())]
    return tokenizer.encode("\n")


class TokenDataset:
    """Um arquivo de tokens aberto como memmap (o sistema lê do disco só o que for usado)."""

    def __init__(self, path: Union[str, Path], dtype: str = "uint16") -> None:
        self.path = Path(path)
        size = os.path.getsize(self.path) if self.path.exists() else 0
        if size == 0:
            self.data = np.zeros(0, dtype=dtype)
        else:
            self.data = np.memmap(self.path, dtype=dtype, mode="r")

    def __len__(self) -> int:
        return len(self.data)

    def _windows(self, starts: np.ndarray, block_size: int):
        import torch

        index = starts[:, None] + np.arange(block_size + 1)[None, :]
        chunk = torch.from_numpy(self.data[index].astype(np.int64))
        # x é a sequência, y é a mesma sequência deslocada em um: o alvo de cada
        # posição é o token seguinte.
        return chunk[:, :-1], chunk[:, 1:]

    def random_batch(self, batch_size: int, block_size: int, rng: np.random.Generator):
        """Sorteia ``batch_size`` janelas de ``block_size`` tokens em posições aleatórias."""
        if len(self) < block_size + 2:
            raise ValueError(
                f"O dataset tem {len(self)} tokens, menos que uma janela de contexto ({block_size}). "
                "Use mais texto ou um --block-size menor."
            )
        starts = rng.integers(0, len(self) - block_size - 1, size=batch_size)
        return self._windows(starts, block_size)

    def fixed_batches(self, batch_size: int, block_size: int, n_batches: int):
        """Janelas igualmente espaçadas, sempre as mesmas a cada chamada.

        Avaliar sempre nos mesmos trechos deixa as medidas comparáveis entre si: se a
        loss de validação caiu, foi o modelo que melhorou, não o sorteio.
        """
        available = (len(self) - 1) // block_size
        n_windows = min(n_batches * batch_size, available)
        if n_windows <= 0:
            return
        starts = np.linspace(0, len(self) - block_size - 1, n_windows).astype(np.int64)
        for offset in range(0, n_windows, batch_size):
            yield self._windows(starts[offset : offset + batch_size], block_size)
