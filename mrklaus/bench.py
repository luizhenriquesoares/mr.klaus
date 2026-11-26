"""Mede a velocidade de treino de cada preset neste aparelho, com dados aleatórios."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import torch

from .config import PRESETS, ModelConfig, fit_batch_to_memory
from .device import (
    autocast_context,
    describe_device,
    is_out_of_memory,
    memory_budget_gb,
    memory_in_use,
    pick_device,
    release_memory,
    resolve_precision,
    usable_precision,
)
from .model import MrKlaus
from .utils import format_count, format_decimal, format_duration


def bench(
    presets: Sequence[str] = ("nano", "small", "base"),
    device_name: str = "auto",
    precision: str = "auto",
    steps: int = 8,
    vocab_size: int = 4096,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Roda alguns passos de treino de cada preset e devolve velocidade e memória.

    Os dados são aleatórios: o que se mede é só o custo de cada passo. Serve para
    escolher o maior preset que o aparelho aguenta antes de gastar horas treinando.
    """
    say = print if verbose else (lambda *a, **k: None)
    device = pick_device(device_name)
    precision = usable_precision(device, resolve_precision(device, precision))
    say(f"mr.klaus · bench em {describe_device(device)} · precisão {precision}\n")
    say(f"{'preset':<7} {'parâmetros':>11} {'lote':>9} {'tokens/s':>9} {'treino padrão':>24} {'memória':>9}")
    rows: List[Dict[str, Any]] = []
    for name in presets:
        if name not in PRESETS:
            raise ValueError(f"Preset desconhecido: {name}. Opções: {', '.join(PRESETS)}")
        settings = PRESETS[name]
        config = ModelConfig(vocab_size=vocab_size, dropout=0.1, **settings["model"])
        batch = settings["train"]["batch_size"]
        accum = settings["train"]["grad_accum"]
        row: Dict[str, Any] = {"preset": name, "block_size": config.block_size}
        model = None
        try:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = MrKlaus(config).to(device)
            row["n_params"] = model.num_parameters()
            # O mesmo ajuste de lote que o treino faria neste aparelho.
            budget = memory_budget_gb(device)
            if budget is not None:
                batch, accum = fit_batch_to_memory(config, batch, accum, row["n_params"], budget, device.type)
            row["batch_size"], row["grad_accum"] = batch, accum
            optimizer = model.configure_optimizer(3e-4, 0.1, (0.9, 0.95), device.type)
            timings = []
            for index in range(steps + 2):
                x = torch.randint(0, vocab_size, (batch, config.block_size), device=device)
                y = torch.randint(0, vocab_size, (batch, config.block_size), device=device)
                started = time.time()
                with autocast_context(device, precision):
                    _, loss = model(x, y)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                loss.item()  # espera a GPU terminar antes de parar o relógio
                if index >= 2:  # os dois primeiros passos são aquecimento
                    timings.append(time.time() - started)
            per_batch = sum(timings) / len(timings)
            row["tokens_per_s"] = batch * config.block_size / per_batch
            row["seconds_per_step"] = per_batch * accum
            row["full_run_s"] = row["seconds_per_step"] * settings["train"]["max_steps"]
            row["memory_gb"] = memory_in_use(device)
            memory = f"{format_decimal(row['memory_gb'])} GB" if row["memory_gb"] is not None else "-"
            full = f"{settings['train']['max_steps']} passos ≈ {format_duration(row['full_run_s'])}"
            say(
                f"{name:<7} {format_count(row['n_params']):>11} {f'{batch}x{config.block_size}':>9} "
                f"{format_count(row['tokens_per_s']):>9} {full:>24} {memory:>9}"
            )
        except (RuntimeError, MemoryError) as error:
            if not is_out_of_memory(error):
                raise
            row["error"] = "sem memória"
            say(f"{name:<7} não coube na memória deste aparelho")
        finally:
            del model
            release_memory(device)
        rows.append(row)
    say("\nO tempo de \"treino padrão\" não conta as avaliações e pode crescer se o aparelho esquentar.")
    return rows
