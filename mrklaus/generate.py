"""Geração de texto: como escolher o próximo token a partir dos logits do modelo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence

import torch

from .model import MrKlaus


@dataclass
class SamplerConfig:
    """Controles de amostragem.

    - ``temperature``: abaixo de 1 deixa o texto mais previsível, acima mais ousado.
      Zero escolhe sempre o token mais provável.
    - ``top_k``: considera só os k tokens mais prováveis (0 desliga).
    - ``top_p``: considera o menor grupo de tokens cuja probabilidade somada chega a p
      (1 desliga).
    - ``min_p``: descarta tokens com probabilidade menor que min_p vezes a do mais
      provável (0 desliga).
    - ``repetition_penalty``: acima de 1 desestimula repetir tokens usados há pouco.
    - ``repetition_window``: quantos tokens recentes contam para a penalidade.
    """

    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    min_p: float = 0.0
    repetition_penalty: float = 1.1
    repetition_window: int = 64


def sample_next(
    logits: torch.Tensor,
    history: Sequence[int],
    config: SamplerConfig,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Escolhe um token a partir de um vetor de logits (1 dimensão, na CPU).

    A amostragem roda na CPU de propósito: o vetor é pequeno e assim não depende
    de quais operações a GPU do aparelho suporta.
    """
    logits = logits.detach().float().cpu().clone()

    if config.repetition_penalty != 1.0 and config.repetition_window > 0 and len(history) > 0:
        recent = torch.tensor(sorted(set(history[-config.repetition_window :])), dtype=torch.long)
        values = logits[recent]
        # Logit positivo é dividido, negativo é multiplicado: nos dois casos o token perde força.
        logits[recent] = torch.where(
            values > 0, values / config.repetition_penalty, values * config.repetition_penalty
        )

    if config.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / config.temperature

    if 0 < config.top_k < logits.numel():
        kth = torch.topk(logits, config.top_k).values[-1]
        logits[logits < kth] = float("-inf")

    probs = torch.softmax(logits, dim=-1)

    if config.min_p > 0:
        probs[probs < config.min_p * probs.max()] = 0.0
        probs = probs / probs.sum()

    if 0 < config.top_p < 1:
        sorted_probs, sorted_index = torch.sort(probs, descending=True)
        before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        # Corta os tokens que só entram depois que a soma já passou de top_p.
        # O mais provável nunca é cortado.
        sorted_probs[before >= config.top_p] = 0.0
        probs = torch.zeros_like(probs).scatter_(0, sorted_index, sorted_probs)
        probs = probs / probs.sum()

    return int(torch.multinomial(probs, num_samples=1, generator=generator))


def generate_tokens(
    model: MrKlaus,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    sampler: Optional[SamplerConfig] = None,
    stop_ids: Iterable[int] = (),
    seed: Optional[int] = None,
    use_cache: bool = True,
) -> Iterator[int]:
    """Gera até ``max_new_tokens`` tokens, um por vez (para imprimir enquanto gera).

    Para em silêncio se sortear um token de ``stop_ids``.
    """
    sampler = sampler or SamplerConfig()
    stop = set(stop_ids)
    if len(prompt_ids) == 0:
        raise ValueError("O prompt precisa ter pelo menos um token.")
    was_training = model.training
    model.eval()
    try:
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        block_size = model.config.block_size
        history: List[int] = list(prompt_ids)
        cache = model.new_cache() if use_cache else None
        pending = history[-block_size:]  # tokens que o modelo ainda não viu

        for _ in range(max_new_tokens):
            if cache is None:
                logits = model.next_token_logits(history[-block_size:])
            else:
                if cache.length + len(pending) > block_size:
                    # O contexto encheu. Recomeça o cache com a metade mais recente do
                    # texto: o modelo esquece o começo, mas continua dentro do que viu
                    # no treino, e o custo de recalcular é pago só de vez em quando.
                    cache = model.new_cache()
                    pending = history[-max(1, block_size // 2) :]
                logits = model.next_token_logits(pending, cache)
            token = sample_next(logits, history, sampler, generator)
            if token in stop:
                break
            history.append(token)
            pending = [token]
            yield token
    finally:
        model.train(was_training)
