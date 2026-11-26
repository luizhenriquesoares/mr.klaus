"""Escolha do aparelho (GPU da Apple, GPU NVIDIA ou CPU) e da precisão numérica."""

from __future__ import annotations

import contextlib
import gc
import os
import sys
from typing import Optional

import torch


def pick_device(name: str = "auto") -> torch.device:
    """``auto`` usa a melhor opção disponível: CUDA, depois MPS (Apple Silicon), depois CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Você pediu --device cuda, mas este PyTorch não encontrou GPU NVIDIA.")
    if device.type == "mps" and not mps_available():
        raise RuntimeError(
            "Você pediu --device mps, mas a GPU da Apple não está disponível. "
            "É preciso um Mac com Apple Silicon, macOS 12.3 ou mais novo e o PyTorch para arm64."
        )
    return device


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"GPU NVIDIA ({torch.cuda.get_device_name(device)})"
    if device.type == "mps":
        return "GPU da Apple (MPS)"
    return f"CPU ({torch.get_num_threads()} threads)"


def resolve_precision(device: torch.device, requested: str = "auto") -> str:
    """Decide entre fp32, bf16 e fp16.

    Precisão mista (16 bits) quase dobra a velocidade em GPU NVIDIA. No MPS o ganho
    é pequeno e o suporte depende da versão do PyTorch, então ``auto`` fica em fp32
    ali; dá para pedir ``--precision bf16`` e testar.
    """
    if requested not in ("auto", "fp32", "bf16", "fp16"):
        raise ValueError("precision precisa ser auto, fp32, bf16 ou fp16.")
    if requested != "auto":
        return requested
    if device.type == "cuda":
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    return "fp32"


def autocast_context(device: torch.device, precision: str):
    """Contexto que roda as contas pesadas em 16 bits (ou não faz nada em fp32)."""
    if precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def usable_precision(device: torch.device, precision: str) -> str:
    """Testa se a precisão pedida funciona neste aparelho; se não, volta para fp32."""
    if precision == "fp32":
        return precision
    try:
        with autocast_context(device, precision):
            probe = torch.ones(4, 4, device=device)
            float((probe @ probe).float().sum())
        return precision
    except Exception as error:  # noqa: BLE001 - qualquer falha aqui significa "não suportado"
        print(f"Aviso: precisão {precision} não funciona neste aparelho ({error}). Usando fp32.")
        return "fp32"


def make_grad_scaler(device: torch.device, precision: str):
    """Com fp16 o gradiente pode zerar por falta de precisão; o scaler evita isso.

    Só é necessário (e só é suportado em todas as versões) com fp16 em CUDA.
    """
    enabled = precision == "fp16" and device.type == "cuda"
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def total_memory_gb(device: torch.device) -> Optional[float]:
    """Memória total disponível para o treino, em GB.

    Em GPU NVIDIA é a memória da placa. No Mac a GPU divide a memória com o
    sistema, então vale a RAM do aparelho (a mesma conta serve para CPU).
    """
    try:
        if device.type == "cuda":
            return torch.cuda.get_device_properties(device).total_memory / 1e9
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError, RuntimeError):
        return None


def memory_budget_gb(device: torch.device) -> Optional[float]:
    """Quanto da memória o treino pode usar sem sufocar o resto do sistema."""
    total = total_memory_gb(device)
    if total is None:
        return None
    # No Mac e na CPU o sistema e os outros programas usam a mesma memória.
    return total * (0.7 if device.type == "cuda" else 0.35)


def memory_in_use(device: torch.device) -> Optional[float]:
    """Memória em uso, em GB: da GPU quando há uma, senão o pico do processo."""
    try:
        if device.type == "cuda":
            return torch.cuda.max_memory_allocated(device) / 1e9
        if device.type == "mps":
            return torch.mps.driver_allocated_memory() / 1e9
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # O macOS informa em bytes; o Linux, em kilobytes.
        return peak / 1e9 if sys.platform == "darwin" else peak / 1e6
    except Exception:  # noqa: BLE001 - é só um número informativo
        return None


def is_out_of_memory(error: BaseException) -> bool:
    """Reconhece o erro de falta de memória da GPU da Apple, da NVIDIA e da CPU."""
    if isinstance(error, MemoryError):
        return True
    text = str(error).lower()
    return isinstance(error, RuntimeError) and any(
        hint in text for hint in ("out of memory", "can't allocate memory", "not enough memory")
    )


def release_memory(device: torch.device) -> None:
    """Devolve ao sistema a memória que o PyTorch guarda para reaproveitar."""
    gc.collect()
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - é só limpeza
        pass
