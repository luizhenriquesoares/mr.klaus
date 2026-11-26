"""Linha de comando: ``mrklaus fetch | prepare | train | generate | info | bench``."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__
from .config import PRESETS

DEFAULT_INPUT = "dados"
DEFAULT_DATA = "processado"
DEFAULT_OUT = "checkpoints/mrklaus"
DEFAULT_CKPT = DEFAULT_OUT + "/best.pt"
INTERRUPTED = 130  # código de saída de um comando parado com Ctrl+C


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrklaus",
        description="mr.klaus: uma LLM escrita do zero em PyTorch, treinada com os seus textos.",
        epilog="Fluxo básico:  mrklaus prepare  →  mrklaus train  →  mrklaus generate --prompt \"...\"",
    )
    parser.add_argument("--version", action="version", version=f"mr.klaus {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="comando")

    # ------------------------------------------------------------------ fetch
    p = sub.add_parser(
        "fetch",
        help="baixa uma parte de um conjunto de dados do Hugging Face, já como texto de treino",
        description="Baixa uma parte de um conjunto de dados do Hugging Face e grava o texto dos "
        "registros em conjuntos/. Rodar de novo continua de onde parou. Se o conjunto pedir login, o "
        "comando pede o token e não mostra o que você cola.",
    )
    p.add_argument("dataset", metavar="CONJUNTO",
                   help="endereço da página do conjunto (https://huggingface.co/datasets/dono/conjunto) "
                        "ou só dono/conjunto")
    p.add_argument("-o", "--out", default=None,
                   help="pasta de destino (padrão: conjuntos/dono__conjunto/)")
    p.add_argument("--max-mb", type=float, default=30.0,
                   help="quanto texto juntar, em megabytes (padrão: 30)")
    p.add_argument("--include", nargs="+", default=[], metavar="PADRÃO",
                   help="usa só estas pastas ou arquivos do conjunto (aceita *)")
    p.add_argument("--exclude", nargs="+", default=[], metavar="PADRÃO",
                   help="deixa de fora estas pastas ou arquivos (aceita *)")
    p.add_argument("--revision", default="main", help="ramo ou versão do conjunto (padrão: main)")
    p.add_argument("--list", action="store_true", help="só mostra o que o conjunto tem, sem baixar")
    p.set_defaults(func=cmd_fetch)

    # ---------------------------------------------------------------- prepare
    p = sub.add_parser("prepare", help="lê os textos, treina o tokenizer e monta o dataset")
    p.add_argument("-i", "--input", nargs="+", default=[DEFAULT_INPUT], metavar="CAMINHO",
                   help=f"arquivos ou pastas com PDFs e textos (padrão: {DEFAULT_INPUT}/)")
    p.add_argument("-o", "--out", default=DEFAULT_DATA, help=f"pasta do dataset (padrão: {DEFAULT_DATA}/)")
    p.add_argument("--vocab-size", default="auto",
                   help="tamanho do vocabulário; 'auto' escolhe pelo tamanho do corpus (padrão: auto)")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="fração do texto reservada para validação (padrão: 0.05)")
    p.add_argument("--tokenizer", default=None, metavar="ARQUIVO",
                   help="reaproveita um tokenizer pronto (tokenizer.json ou um checkpoint .pt)")
    p.add_argument("--ext", nargs="*", default=[], metavar="EXT",
                   help="extensões extras a ler como texto puro, por exemplo: --ext csv py")
    p.add_argument("--pdf-raw", action="store_true",
                   help="usa o texto dos PDFs como sai, sem juntar linhas nem tirar cabeçalhos")
    p.add_argument("--workers", type=int, default=None,
                   help="processos para extrair PDFs em paralelo (padrão: um por núcleo, até 8)")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=cmd_prepare)

    # ------------------------------------------------------------------ train
    p = sub.add_parser("train", help="treina o modelo")
    p.add_argument("--data", default=None, help=f"pasta do dataset (padrão: {DEFAULT_DATA}/)")
    p.add_argument("--out", default=None, help=f"pasta dos checkpoints (padrão: {DEFAULT_OUT}/)")
    p.add_argument("--preset", choices=list(PRESETS), default=None,
                   help="tamanho do modelo (padrão: small)")
    p.add_argument("--resume", action="store_true", help="continua o treino que está em --out")
    p.add_argument("--init-from", default=None, metavar="CHECKPOINT",
                   help="começa dos pesos de outro checkpoint (ajuste fino em textos novos)")
    p.add_argument("--overwrite", action="store_true", help="apaga o treino que já existe em --out")
    p.add_argument("--allow-sleep", action="store_true",
                   help="deixa o Mac dormir por inatividade durante o treino (o padrão é mantê-lo acordado)")

    g = p.add_argument_group("arquitetura (sobrepõe o preset)")
    g.add_argument("--n-layer", type=int, default=None, help="número de blocos")
    g.add_argument("--n-head", type=int, default=None, help="cabeças de atenção")
    g.add_argument("--n-kv-head", type=int, default=None, help="cabeças de chave/valor (GQA)")
    g.add_argument("--n-embd", type=int, default=None, help="dimensão dos vetores")
    g.add_argument("--block-size", type=int, default=None, help="contexto máximo, em tokens")
    g.add_argument("--dropout", default=None, help="número entre 0 e 1, ou 'auto' (padrão: auto)")
    g.add_argument("--no-qk-norm", dest="qk_norm", action="store_const", const=False, default=None,
                   help="desliga a normalização de consultas e chaves")
    g.add_argument("--no-tie-weights", dest="tie_weights", action="store_const", const=False, default=None,
                   help="não compartilha pesos entre embedding e saída")

    g = p.add_argument_group("treino (sobrepõe o preset)")
    g.add_argument("--max-steps", type=int, default=None, help="total de passos de treino")
    g.add_argument("--batch-size", type=int, default=None, help="sequências por lote")
    g.add_argument("--grad-accum", type=int, default=None, help="lotes acumulados por passo")
    g.add_argument("--lr", type=float, default=None, help="taxa de aprendizado máxima")
    g.add_argument("--min-lr-ratio", type=float, default=None, help="fração da lr no fim do treino")
    g.add_argument("--warmup-steps", type=int, default=None, help="passos de aquecimento")
    g.add_argument("--weight-decay", type=float, default=None)
    g.add_argument("--grad-clip", type=float, default=None, help="norma máxima do gradiente (0 desliga)")
    g.add_argument("--eval-every", type=int, default=None, help="avalia a cada N passos")
    g.add_argument("--eval-batches", type=int, default=None, help="lotes usados em cada avaliação")
    g.add_argument("--log-every", type=int, default=None, help="imprime a cada N passos")
    g.add_argument("--patience", type=int, default=None,
                   help="para após N avaliações sem melhora (0 desliga; padrão: 5)")
    g.add_argument("--sample-tokens", type=int, default=None,
                   help="tamanho da amostra mostrada a cada avaliação (0 desliga)")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--device", default=None, help="auto, mps, cuda ou cpu (padrão: auto)")
    g.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default=None)
    g.add_argument("--compile", dest="compile", action="store_const", const=True, default=None,
                   help="usa torch.compile (vale a pena em GPU NVIDIA)")
    p.set_defaults(func=cmd_train)

    # --------------------------------------------------------------- generate
    p = sub.add_parser("generate", help="gera texto com um modelo treinado")
    p.add_argument("--ckpt", default=DEFAULT_CKPT, help=f"checkpoint (padrão: {DEFAULT_CKPT})")
    p.add_argument("-p", "--prompt", default="", help="começo do texto")
    p.add_argument("-n", "--max-tokens", type=int, default=300, help="quantos tokens gerar (padrão: 300)")
    p.add_argument("--num-samples", type=int, default=1, help="quantos textos gerar")
    p.add_argument("-t", "--temperature", type=float, default=0.8,
                   help="criatividade: 0 = sempre o mais provável (padrão: 0.8)")
    p.add_argument("--top-k", type=int, default=50, help="só os k tokens mais prováveis (0 desliga)")
    p.add_argument("--top-p", type=float, default=0.95, help="amostragem por núcleo (1 desliga)")
    p.add_argument("--min-p", type=float, default=0.0, help="corta tokens muito improváveis (0 desliga)")
    p.add_argument("--repetition-penalty", type=float, default=1.1,
                   help="acima de 1 desestimula repetições (padrão: 1.1)")
    p.add_argument("--repetition-window", type=int, default=64,
                   help="tokens recentes considerados na penalidade")
    p.add_argument("--seed", type=int, default=None, help="fixe para repetir o mesmo resultado")
    p.add_argument("--device", default="auto")
    p.add_argument("--interactive", action="store_true", help="modo conversa: você escreve, ele continua")
    p.add_argument("--qa", action="store_true",
                   help="trata o prompt como uma pergunta e gera a resposta (para modelos treinados "
                        "com registros de pergunta e resposta, como os do mrklaus fetch)")
    p.set_defaults(func=cmd_generate)

    # ------------------------------------------------------------------- info
    p = sub.add_parser("info", help="mostra os dados de um checkpoint")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.set_defaults(func=cmd_info)

    # ------------------------------------------------------------------ bench
    p = sub.add_parser("bench", help="mede a velocidade de cada tamanho de modelo neste aparelho")
    p.add_argument("--presets", nargs="+", default=["nano", "small", "base"], choices=list(PRESETS))
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.set_defaults(func=cmd_bench)
    return parser


# -------------------------------------------------------------------- comandos


def cmd_fetch(args: argparse.Namespace) -> int:
    from .hub import fetch_dataset

    try:
        fetch_dataset(
            args.dataset,
            out_dir=args.out,
            max_mb=args.max_mb,
            include=args.include,
            exclude=args.exclude,
            revision=args.revision,
            list_only=args.list,
        )
    except KeyboardInterrupt:
        print(
            "\nInterrompido. O que já foi baixado está guardado: rode o mesmo comando para continuar.",
            file=sys.stderr,
        )
        return INTERRUPTED
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from .data import prepare_dataset

    tokenizer = None
    if args.tokenizer:
        tokenizer = _load_tokenizer(args.tokenizer)
    vocab_size = args.vocab_size if args.vocab_size == "auto" else int(args.vocab_size)
    prepare_dataset(
        args.input,
        args.out,
        vocab_size=vocab_size,
        val_fraction=args.val_frac,
        tokenizer=tokenizer,
        extra_exts=args.ext,
        seed=args.seed,
        pdf_raw=args.pdf_raw,
        workers=args.workers,
    )
    hint = f"mrklaus train --data {args.out}"
    name = Path(args.out).name
    if name and Path(args.out) != Path(DEFAULT_DATA):
        # Outro dataset, outra pasta de treino: o modelo de checkpoints/mrklaus/ não é tocado.
        hint += f" --out checkpoints/{name}"
    print(f"Próximo passo:  {hint}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import train

    model_keys = ("n_layer", "n_head", "n_kv_head", "n_embd", "block_size", "qk_norm", "tie_weights")
    train_keys = (
        "max_steps", "batch_size", "grad_accum", "lr", "min_lr_ratio", "warmup_steps", "weight_decay",
        "grad_clip", "eval_every", "eval_batches", "log_every", "patience", "sample_tokens", "seed",
        "device", "precision", "compile",
    )  # fmt: skip
    result = train(
        data_dir=args.data,
        out_dir=args.out,
        preset=args.preset,
        resume=args.resume,
        init_from=args.init_from,
        overwrite=args.overwrite,
        model_overrides={k: getattr(args, k) for k in model_keys},
        train_overrides={k: getattr(args, k) for k in train_keys},
        dropout=args.dropout,
        stay_awake=not args.allow_sleep,
    )
    # Ctrl+C salva o treino, mas o comando termina como interrompido (130, a convenção
    # do terminal): em "mrklaus train && mrklaus generate" o que vem depois não roda.
    return INTERRUPTED if result.get("stopped") == "interrompido" else 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .checkpoint import load_model
    from .device import pick_device
    from .generate import SamplerConfig, generate_tokens
    from .records import format_question
    from .utils import format_decimal

    device = pick_device(args.device)
    model, tokenizer, data = load_model(args.ckpt, device)
    # Sem prompt, a geração parte do contexto escolhido no treino (em geral, o começo de uma linha).
    start = [int(i) for i in data.get("start_ids") or [] if 0 <= int(i) < tokenizer.vocab_size]
    # Em um corpus de registros, cada pergunta vem logo depois do marcador de fim do
    # registro anterior. Com --qa o prompt repete esse contexto.
    starts_documents = tokenizer.eot_id is not None and start == [tokenizer.eot_id]
    sampler = SamplerConfig(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
    )
    stop = [tokenizer.eot_id] if tokenizer.eot_id is not None else []

    def run(prompt: str, seed: Optional[int]) -> None:
        shown = prompt
        # No modo conversa a pergunta já está na tela: aparece só a resposta, depois de "klaus>".
        chat = args.qa and args.interactive and bool(prompt.strip())
        if args.qa and prompt.strip():
            prompt = format_question(prompt)
            shown = "klaus> " if chat else prompt
        ids = tokenizer.encode(prompt)
        if not ids:
            ids = start or tokenizer.encode("\n")
        elif args.qa and starts_documents:
            ids = start + ids
        decoder = tokenizer.stream_decoder()
        sys.stdout.write(shown)
        sys.stdout.flush()
        started = time.time()
        count = 0
        for token in generate_tokens(model, ids, args.max_tokens, sampler, stop_ids=stop, seed=seed):
            piece = decoder.feed(token)
            if chat:  # a resposta começa com um espaço, que já está depois de "klaus>"
                piece = piece.lstrip()
                chat = not piece
            sys.stdout.write(piece)
            sys.stdout.flush()
            count += 1
        sys.stdout.write(decoder.flush() + "\n")
        sys.stdout.flush()
        elapsed = max(time.time() - started, 1e-9)
        print(f"[{count} tokens em {format_decimal(elapsed)}s, {count / elapsed:.0f} tokens/s]", file=sys.stderr)

    if args.interactive:
        if args.qa:
            print("mr.klaus · modo interativo. Escreva uma pergunta e aperte Enter.")
        else:
            print("mr.klaus · modo interativo. Escreva o começo de um texto e aperte Enter.")
        print("Linha vazia ou /sair encerra.\n")
        turn = 0
        while True:
            try:
                prompt = input("você> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt.strip() or prompt.strip() in ("/sair", "/exit", "/quit"):
                break
            try:
                run(prompt, None if args.seed is None else args.seed + turn)
            except KeyboardInterrupt:
                print("\n[interrompido]")
            turn += 1
            print()
        return 0

    for index in range(args.num_samples):
        if args.num_samples > 1:
            print(f"--- amostra {index + 1} ---")
        run(args.prompt, None if args.seed is None else args.seed + index)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    import math

    from .checkpoint import load_model
    from .utils import format_count

    model, tokenizer, data = load_model(args.ckpt)
    config = model.config
    metrics = data.get("metrics", {})
    yes_no = {True: "sim", False: "não"}
    print(f"mr.klaus · {args.ckpt}")
    print(f"  parâmetros     {format_count(model.num_parameters())}")
    print(
        f"  arquitetura    {config.n_layer} camadas · {config.n_head} cabeças "
        f"({config.n_kv_head} de chave/valor) · {config.n_embd} dimensões · contexto {config.block_size}"
    )
    print(
        f"  extras         dropout {config.dropout} · QK-norm: {yes_no[bool(config.qk_norm)]} · "
        f"pesos compartilhados: {yes_no[bool(config.tie_weights)]}"
    )
    print(f"  vocabulário    {tokenizer.vocab_size} tokens")
    print(f"  passo          {data.get('step')}")
    for key, label in (("train_loss", "loss treino"), ("val_loss", "loss validação")):
        value = metrics.get(key)
        if isinstance(value, float) and math.isfinite(value):
            print(f"  {label:<14} {value:.3f} (perplexidade {math.exp(min(value, 20)):.1f})")
    train_config = data.get("train_config", {})
    print(f"  dados          {train_config.get('data_dir')}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import bench

    bench(args.presets, args.device, args.precision, args.steps)
    return 0


def _load_tokenizer(path: str):
    from .tokenizer import BPETokenizer

    if path.endswith(".json"):
        return BPETokenizer.load(path)
    from .checkpoint import load_checkpoint

    return BPETokenizer.from_dict(load_checkpoint(path)["tokenizer"])


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except (FileNotFoundError, FileExistsError, ValueError, FloatingPointError) as error:
        if os.environ.get("MRKLAUS_DEBUG"):
            raise
        print(f"Erro: {error}", file=sys.stderr)
        return 1
    except (RuntimeError, MemoryError) as error:
        from .device import is_out_of_memory

        if os.environ.get("MRKLAUS_DEBUG") or not is_out_of_memory(error):
            raise
        print(
            "Erro: faltou memória, mesmo com o menor lote. Feche outros programas ou use um contexto "
            "menor (--block-size) ou um preset menor.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
