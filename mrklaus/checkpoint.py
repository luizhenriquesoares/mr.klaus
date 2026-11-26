"""Salvar e abrir checkpoints.

Um checkpoint é um arquivo só, com os pesos, a configuração do modelo, o
tokenizer e o contexto de onde a geração parte quando não há prompt. Dá para
gerar texto com ele sem mais nenhum arquivo por perto.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch

from .config import ModelConfig, TrainConfig
from .model import MrKlaus
from .tokenizer import BPETokenizer

FORMAT = "mrklaus-checkpoint"
LAST = "last.pt"  # estado mais recente, com o otimizador: serve para continuar o treino
BEST = "best.pt"  # melhor resultado na validação, só os pesos: serve para gerar texto


def save_checkpoint(
    path: Union[str, Path],
    model: MrKlaus,
    tokenizer: BPETokenizer,
    train_config: TrainConfig,
    step: int,
    best_loss: float,
    metrics: Optional[Dict[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    start_ids: Optional[Sequence[int]] = None,
) -> None:
    payload = {
        "format": FORMAT,
        "version": 1,
        "model": model.state_dict(),
        "model_config": model.config.to_dict(),
        "train_config": train_config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": int(step),
        "best_loss": float(best_loss),
        "metrics": dict(metrics or {}),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        # Ver pick_start_ids em data.py: o contexto inicial é escolhido pelos dados do treino.
        "start_ids": [int(i) for i in start_ids] if start_ids else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Grava em um arquivo temporário e troca no final: se o treino for interrompido
    # no meio da gravação, o checkpoint anterior continua inteiro.
    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Não achei o checkpoint: {path}")
    try:
        # weights_only=True só aceita tensores e tipos simples: abrir um checkpoint
        # baixado de outra pessoa não executa código.
        data = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch antigo, sem o parâmetro weights_only
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} não é um checkpoint do mr.klaus.")
    return data


def load_model(
    path: Union[str, Path], device: Optional[torch.device] = None
) -> Tuple[MrKlaus, BPETokenizer, Dict[str, Any]]:
    """Abre um checkpoint e devolve (modelo pronto para gerar, tokenizer, dados do checkpoint)."""
    data = load_checkpoint(path)
    model = MrKlaus(ModelConfig.from_dict(data["model_config"]))
    model.load_state_dict(data["model"])
    if device is not None:
        model.to(device)
    model.eval()
    return model, BPETokenizer.from_dict(data["tokenizer"]), data
