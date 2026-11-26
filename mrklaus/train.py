"""O laço de treino.

Técnicas usadas aqui:

- **AdamW** com decaimento de peso só nas matrizes.
- **Aquecimento linear + decaimento em cosseno** da taxa de aprendizado.
- **Acúmulo de gradiente**: simula lotes grandes em máquinas com pouca memória.
- **Corte de gradiente** (clipping): um lote ruim não desestabiliza o treino.
- **Precisão mista** (bf16/fp16) quando o aparelho suporta.
- **Avaliação em trechos fixos** de treino e validação, com perplexidade.
- **Melhor checkpoint + parada antecipada**: quando a validação para de melhorar,
  o modelo está decorando o texto; o treino para e ``best.pt`` guarda o melhor ponto.
- **Retomada**: Ctrl+C salva o estado e ``--resume`` continua de onde parou.
- **Lote sob medida**: o lote é escolhido pela memória do aparelho e, se mesmo
  assim faltar memória no meio do treino, cai pela metade e o treino segue.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch

from .checkpoint import BEST, LAST, load_checkpoint, save_checkpoint
from .config import (
    PRESETS,
    ModelConfig,
    TrainConfig,
    auto_dropout,
    estimate_training_memory_gb,
    fit_batch_to_memory,
    halve_batch,
)
from .data import TOKENIZER_FILE, TokenDataset, load_meta, pick_start_ids
from .device import (
    autocast_context,
    describe_device,
    is_out_of_memory,
    make_grad_scaler,
    memory_budget_gb,
    memory_in_use,
    pick_device,
    release_memory,
    resolve_precision,
    total_memory_gb,
    usable_precision,
)
from .generate import SamplerConfig, generate_tokens
from .model import MrKlaus
from .records import ANSWER_LABEL, QUESTION_LABEL
from .tokenizer import BPETokenizer
from .utils import format_count, format_decimal, format_duration, keep_awake

LOG_FILE = "log.csv"


def lr_at(step: int, config: TrainConfig) -> float:
    """Taxa de aprendizado no passo ``step``.

    Sobe em linha reta durante o aquecimento (os primeiros gradientes são ruidosos
    e passos grandes ali estragam os pesos) e depois desce em meia onda de cosseno
    até ``lr * min_lr_ratio``.
    """
    min_lr = config.lr * config.min_lr_ratio
    if step < config.warmup_steps:
        return config.lr * (step + 1) / config.warmup_steps
    if step >= config.max_steps:
        return min_lr
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (config.lr - min_lr)


@torch.no_grad()
def evaluate(
    model: MrKlaus,
    dataset: TokenDataset,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    precision: str,
) -> float:
    """Loss média em trechos fixos do dataset (sem dropout, sem atualizar pesos)."""
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    for x, y in dataset.fixed_batches(batch_size, model.config.block_size, n_batches):
        x, y = x.to(device), y.to(device)
        with autocast_context(device, precision):
            _, loss = model(x, y)
        total += float(loss) * x.shape[0]
        count += x.shape[0]
    model.train(was_training)
    return total / count if count else float("nan")


def train(
    data_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
    preset: Optional[str] = None,
    resume: bool = False,
    init_from: Optional[str] = None,
    overwrite: bool = False,
    model_overrides: Optional[Dict[str, Any]] = None,
    train_overrides: Optional[Dict[str, Any]] = None,
    dropout: Union[str, float, None] = None,
    verbose: bool = True,
    stay_awake: bool = False,
) -> Dict[str, Any]:
    """Treina (ou continua treinando) um modelo. Devolve um resumo do resultado.

    ``model_overrides`` e ``train_overrides`` trocam valores do preset; chaves com
    valor ``None`` são ignoradas. ``dropout`` aceita um número ou ``"auto"``. Com
    ``stay_awake`` um Mac não dorme por inatividade enquanto o treino roda: parado,
    ele dormiria mesmo treinando, e dormindo o treino congela.
    """
    # O pedido é feito antes de qualquer trabalho na GPU e cai em qualquer saída, até por erro.
    with keep_awake(stay_awake) as awake:
        return _train(
            data_dir, out_dir, preset, resume, init_from, overwrite, model_overrides, train_overrides,
            dropout, verbose, awake,
        )  # fmt: skip


def _train(
    data_dir: Optional[str],
    out_dir: Optional[str],
    preset: Optional[str],
    resume: bool,
    init_from: Optional[str],
    overwrite: bool,
    model_overrides: Optional[Dict[str, Any]],
    train_overrides: Optional[Dict[str, Any]],
    dropout: Union[str, float, None],
    verbose: bool,
    awake: bool,
) -> Dict[str, Any]:
    say = print if verbose else (lambda *a, **k: None)
    model_overrides = {k: v for k, v in (model_overrides or {}).items() if v is not None}
    train_overrides = {k: v for k, v in (train_overrides or {}).items() if v is not None}
    out_path = Path(out_dir or TrainConfig.out_dir)
    last_path = out_path / LAST

    # ------------------------------------------------------------ configuração
    checkpoint = None
    if resume:
        if not last_path.exists():
            raise FileNotFoundError(f"Não há treino para continuar em {out_path}/ (falta {LAST}).")
        checkpoint = load_checkpoint(last_path)
        config = TrainConfig.from_dict({**checkpoint["train_config"], **train_overrides})
        if data_dir:
            config.data_dir = data_dir
        if model_overrides or preset or dropout is not None:
            say("Aviso: ao continuar um treino a arquitetura vem do checkpoint; opções de modelo foram ignoradas.")
    else:
        if last_path.exists() and not overwrite:
            raise FileExistsError(
                f"Já existe um treino em {out_path}/.\n"
                f"  Para continuar de onde parou:  mrklaus train --out {out_path} --resume\n"
                "  Para começar outro do zero:    --out OUTRA_PASTA  (ou --overwrite para apagar este)"
            )
        if init_from:
            checkpoint = load_checkpoint(init_from)
        preset = preset or TrainConfig.preset
        if preset not in PRESETS:
            raise ValueError(f"Preset desconhecido: {preset}. Opções: {', '.join(PRESETS)}")
        config = TrainConfig.from_dict({**PRESETS[preset]["train"], "preset": preset, **train_overrides})
        config.data_dir = data_dir or TrainConfig.data_dir
    config.out_dir = str(out_path)
    _validate(config)

    # ------------------------------------------------------------------- dados
    data_path = Path(config.data_dir)
    meta = load_meta(data_path)
    tokenizer = BPETokenizer.load(data_path / TOKENIZER_FILE)
    train_set = TokenDataset(data_path / "train.bin", meta["dtype"])
    val_set = TokenDataset(data_path / "val.bin", meta["dtype"])
    # De onde partem as amostras do treino e a geração sem prompt (vai dentro do checkpoint).
    start_ids = pick_start_ids(train_set.data, tokenizer)
    asks_questions = _has_questions(train_set.data, tokenizer, start_ids)

    # ------------------------------------------------------------------ modelo
    dropout_note = ""
    if checkpoint is not None:
        if BPETokenizer.from_dict(checkpoint["tokenizer"]) != tokenizer:
            source = init_from or last_path
            raise ValueError(
                "O tokenizer destes dados é diferente do tokenizer do checkpoint.\n"
                f"Prepare os dados com o tokenizer do modelo:  mrklaus prepare --tokenizer {source} ..."
            )
        model_dict = dict(checkpoint["model_config"])
        if not resume:
            # Ajuste fino: a arquitetura é a do checkpoint; só o dropout pode mudar.
            if dropout is not None and dropout != "auto":
                model_dict["dropout"] = float(dropout)
            ignored = sorted(set(model_overrides) - {"dropout"})
            if ignored:
                say(f"Aviso: --init-from mantém a arquitetura do checkpoint; ignorei {', '.join(ignored)}.")
        model_config = ModelConfig.from_dict(model_dict)
    else:
        model_dict = {**PRESETS[config.preset]["model"], **model_overrides}
        if dropout is None or dropout == "auto":
            model_dict["dropout"] = auto_dropout(len(train_set))
            dropout_note = " (automático, pelo tamanho do corpus)"
        else:
            model_dict["dropout"] = float(dropout)
        model_config = ModelConfig(vocab_size=tokenizer.vocab_size, **model_dict)

    block_size = model_config.block_size
    if len(train_set) < block_size + 2:
        raise ValueError(
            f"O treino tem {len(train_set)} tokens, menos que o contexto do modelo ({block_size}). "
            "Use mais texto ou um --block-size menor."
        )
    has_val = len(val_set) >= block_size + 2

    device = pick_device(config.device)
    precision = usable_precision(device, resolve_precision(device, config.precision))
    torch.manual_seed(config.seed)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:  # noqa: BLE001 - otimização opcional
        pass

    model = MrKlaus(model_config)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    model.to(device)

    # Lote sob medida para a memória do aparelho, a não ser que você tenha escolhido um.
    batch_note = ""
    budget = memory_budget_gb(device)
    chose_batch = "batch_size" in train_overrides or "grad_accum" in train_overrides
    if budget is not None and not resume and not chose_batch:
        n_params = model.num_parameters()
        fitted = fit_batch_to_memory(
            model_config, config.batch_size, config.grad_accum, n_params, budget, device.type
        )
        if fitted != (config.batch_size, config.grad_accum):
            config.batch_size, config.grad_accum = fitted
            batch_note = f" (ajustado à memória deste aparelho, {total_memory_gb(device):.0f} GB)"
        needed = estimate_training_memory_gb(model_config, config.batch_size, n_params, device.type)
        if needed > budget:
            batch_note = (
                f" (o menor lote possível; mesmo assim o treino deve usar uns {format_decimal(needed)} GB, "
                f"muito para os {total_memory_gb(device):.0f} GB deste aparelho)"
            )
    optimizer = model.configure_optimizer(config.lr, config.weight_decay, (config.beta1, config.beta2), device.type)
    scaler = make_grad_scaler(device, precision)

    start_step = 0
    best_loss = float("inf")
    best_step = 0
    if resume:
        start_step = int(checkpoint["step"])
        best_loss = float(checkpoint.get("best_loss", float("inf")))
        best_step = int(checkpoint.get("metrics", {}).get("best_step", 0))
        if checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
    checkpoint = None  # libera a memória

    forward_model = model
    if config.compile:
        try:
            forward_model = torch.compile(model)
        except Exception as error:  # noqa: BLE001
            say(f"Aviso: torch.compile não funcionou aqui ({error}). Seguindo sem compilar.")

    # --------------------------------------------------------------- cabeçalho
    tokens_per_step = config.batch_size * config.grad_accum * block_size
    passes = config.max_steps * tokens_per_step / max(1, len(train_set))
    n_params = model.num_parameters()
    say("mr.klaus · treino")
    say(f"  aparelho   {describe_device(device)} · precisão {precision}")
    say(
        f"  modelo     {config.preset} · {model_config.n_layer} camadas · {model_config.n_head} cabeças · "
        f"{model_config.n_embd} dimensões · contexto {block_size} · {format_count(n_params)} parâmetros"
    )
    say(
        f"  dados      {format_count(len(train_set))} tokens de treino · "
        f"{format_count(len(val_set))} de validação · vocabulário {tokenizer.vocab_size}"
    )
    say(
        f"  lote       {config.batch_size} x {block_size} tokens"
        + (f" x {config.grad_accum} acúmulos" if config.grad_accum > 1 else "")
        + f" = {format_count(tokens_per_step)} tokens por passo{batch_note}"
    )
    say(f"  passos     {config.max_steps} (cerca de {format_decimal(passes)} passagens pelo corpus)")
    say(f"  dropout    {model_config.dropout}{dropout_note}")
    if not has_val:
        say("  Aviso: a validação é pequena demais para este contexto; vou acompanhar só a loss de treino.")
    if n_params > 2 * len(train_set):
        say(
            f"  Aviso: o modelo tem {format_count(n_params)} parâmetros para {format_count(len(train_set))} "
            "tokens de texto. Com tão pouco texto ele decora em vez de aprender; a parada antecipada "
            "cuida disso, mas mais texto ou um preset menor dão resultado melhor."
        )
    if start_step:
        say(f"  continuando do passo {start_step}")
    if start_step >= config.max_steps:
        say(f"Este treino já chegou ao passo {start_step}. Para treinar mais, aumente --max-steps.")
        return {"step": start_step, "best_loss": best_loss, "stopped": "já concluído", "out_dir": str(out_path)}
    if awake:
        say("  O Mac não dorme sozinho enquanto o treino roda. Com a tampa fechada ele dorme, e o treino espera.")
    say("")

    out_path.mkdir(parents=True, exist_ok=True)
    log_path = out_path / LOG_FILE
    if not resume or not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["step", "train_loss", "val_loss", "lr", "elapsed_s"])

    # -------------------------------------------------------------------- laço
    rng = np.random.default_rng(config.seed + start_step)
    step = start_step
    bad_evals = 0
    stopped = "fim dos passos"
    last_metrics: Dict[str, Any] = {}
    run_started = time.time()
    window_started = run_started
    window_loss = torch.zeros((), device=device)
    window_steps = 0
    grad_norm = float("nan")
    model.train()

    def save_last() -> None:
        metrics = {**last_metrics, "best_step": best_step}
        save_checkpoint(last_path, model, tokenizer, config, step, best_loss, metrics, optimizer, start_ids)

    try:
        while step < config.max_steps:
            lr = lr_at(step, config)
            for group in optimizer.param_groups:
                group["lr"] = lr

            step_loss = torch.zeros((), device=device)
            out_of_memory = False
            try:
                for _ in range(config.grad_accum):
                    x, y = train_set.random_batch(config.batch_size, block_size, rng)
                    x, y = x.to(device), y.to(device)
                    with autocast_context(device, precision):
                        _, loss = forward_model(x, y)
                    # Divide para que a soma dos acúmulos equivalha à média de um lote grande.
                    scaled = loss / config.grad_accum
                    if scaler is not None:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                    step_loss += loss.detach().float() / config.grad_accum
            except (RuntimeError, MemoryError) as error:
                if not is_out_of_memory(error) or config.batch_size == 1:
                    raise
                out_of_memory = True
            if out_of_memory:
                # Faltou memória: descarta o passo, corta o lote pela metade e tenta de novo.
                # Fica fora do "except" para o erro já ter soltado os tensores que segurava.
                x = y = loss = scaled = step_loss = None
                optimizer.zero_grad(set_to_none=True)
                release_memory(device)
                previous = config.batch_size
                config.batch_size, config.grad_accum = halve_batch(config.batch_size, config.grad_accum)
                tokens_per_step = config.batch_size * config.grad_accum * block_size
                say(
                    f"Faltou memória com lote de {previous} sequências. Continuando com lote de "
                    f"{config.batch_size} e {config.grad_accum} acúmulos por passo."
                )
                continue
            window_loss += step_loss

            if scaler is not None:
                scaler.unscale_(optimizer)
            if config.grad_clip > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            window_steps += 1

            if step % config.log_every == 0 or step == start_step + 1 or step == config.max_steps:
                mean_loss = float(window_loss) / window_steps
                if not math.isfinite(mean_loss):
                    raise FloatingPointError(
                        "A loss virou NaN/infinito: o treino divergiu. Tente uma taxa de aprendizado menor "
                        "(--lr) ou --precision fp32."
                    )
                elapsed = time.time() - window_started
                speed = window_steps * tokens_per_step / max(elapsed, 1e-9)
                remaining = (config.max_steps - step) * elapsed / window_steps
                say(
                    f"passo {step:>6}/{config.max_steps} | loss {mean_loss:6.3f} | lr {lr:.2e} | "
                    f"grad {grad_norm:5.2f} | {format_count(speed)} tok/s | falta {format_duration(remaining)}"
                )
                window_started = time.time()
                window_loss.zero_()
                window_steps = 0

            if step % config.eval_every == 0 or step == config.max_steps:
                train_loss = evaluate(model, train_set, config.batch_size, config.eval_batches, device, precision)
                val_loss = (
                    evaluate(model, val_set, config.batch_size, config.eval_batches, device, precision)
                    if has_val
                    else float("nan")
                )
                tracked = val_loss if has_val else train_loss
                improved = tracked < best_loss
                if improved:
                    best_loss = tracked
                    best_step = step
                    bad_evals = 0
                else:
                    bad_evals += 1
                last_metrics = {"train_loss": train_loss, "val_loss": val_loss, "step": step}
                save_last()
                if improved:
                    best_metrics = {**last_metrics, "best_step": step}
                    save_checkpoint(
                        out_path / BEST, model, tokenizer, config, step, best_loss, best_metrics, start_ids=start_ids
                    )
                with open(log_path, "a", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerow(
                        [step, f"{train_loss:.5f}", f"{val_loss:.5f}", f"{lr:.6e}", f"{time.time() - run_started:.1f}"]
                    )

                line = f"── avaliação no passo {step}: treino {train_loss:.3f}"
                if has_val:
                    line += f" | validação {val_loss:.3f} (perplexidade {math.exp(min(val_loss, 20)):.1f})"
                line += " | melhor até agora, salvo em best.pt" if improved else f" | sem melhora há {bad_evals} avaliações"
                memory = memory_in_use(device)
                if memory is not None:
                    line += f" | memória {format_decimal(memory)} GB"
                say(line)

                if config.sample_tokens > 0:
                    ids = list(generate_tokens(model, start_ids, config.sample_tokens, SamplerConfig(), seed=config.seed))
                    text = tokenizer.decode(ids, skip_special=True).strip()
                    say("   amostra: " + " ⏎ ".join(part.strip() for part in text.splitlines() if part.strip()))

                if config.patience > 0 and bad_evals >= config.patience:
                    stopped = "parada antecipada"
                    reason = "o modelo começou a decorar o texto" if has_val else "o treino estacionou"
                    say(f"\nA loss não melhora há {bad_evals} avaliações: {reason}. Parando aqui.")
                    break
                # O tempo da avaliação não entra na conta de velocidade.
                window_started = time.time()
    except KeyboardInterrupt:
        stopped = "interrompido"
        say("\nInterrompido. Salvando o estado atual...")
        save_last()
        say(f"Para continuar de onde parou:  mrklaus train --out {out_path} --resume")

    # ------------------------------------------------------------------ resumo
    total = time.time() - run_started
    say(f"\nTreino encerrado ({stopped}) no passo {step}, em {format_duration(total)}.")
    best_path = out_path / BEST
    if best_path.exists():
        name = "validação" if has_val else "treino"
        say(
            f"Melhor loss de {name}: {best_loss:.3f} (perplexidade {math.exp(min(best_loss, 20)):.1f}) "
            f"no passo {best_step}, salvo em {best_path}"
        )
        if asks_questions:
            say(f'Para fazer uma pergunta:  mrklaus generate --ckpt {best_path} --qa --prompt "Sua pergunta"')
            say(f"Para conversar:           mrklaus generate --ckpt {best_path} --qa --interactive")
        else:
            say(f'Para gerar texto:  mrklaus generate --ckpt {best_path} --prompt "Era uma vez"')
    return {
        "step": step,
        "best_loss": best_loss,
        "best_step": best_step,
        "stopped": stopped,
        "out_dir": str(out_path),
        "n_params": n_params,
        "device": device.type,
        "precision": precision,
        "batch_size": config.batch_size,
        "grad_accum": config.grad_accum,
        **{k: v for k, v in last_metrics.items() if k != "step"},
    }


def _has_questions(tokens: np.ndarray, tokenizer: BPETokenizer, start_ids: list) -> bool:
    """O corpus é de registros de pergunta e resposta, como os que o ``mrklaus fetch`` grava?"""
    if tokenizer.eot_id is None or start_ids != [tokenizer.eot_id]:
        return False
    sample = tokenizer.decode(np.asarray(tokens[:20_000]).tolist())
    return sample.count(QUESTION_LABEL) >= 3 and sample.count(ANSWER_LABEL) >= 3


def _validate(config: TrainConfig) -> None:
    for name in ("max_steps", "batch_size", "grad_accum", "eval_every", "eval_batches", "log_every"):
        if getattr(config, name) < 1:
            raise ValueError(f"{name} precisa ser pelo menos 1.")
    if config.lr <= 0:
        raise ValueError("lr precisa ser maior que zero.")
    if config.warmup_steps < 0 or config.patience < 0 or config.sample_tokens < 0:
        raise ValueError("warmup_steps, patience e sample_tokens não podem ser negativos.")
