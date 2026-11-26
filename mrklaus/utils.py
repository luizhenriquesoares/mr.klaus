"""Pequenos utilitários de terminal, sem dependências."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import time
from typing import Iterator

# Vem com o macOS: enquanto roda, o sistema não dorme por inatividade.
CAFFEINATE = "/usr/bin/caffeinate"
STARTUP_CHECK = 0.2  # segundos: se o caffeinate sair antes disso, o pedido não valeu


def format_count(value: float) -> str:
    """1234567 -> '1,23M'."""
    value = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= limit:
            return f"{value / limit:.2f}".replace(".", ",") + suffix
    return str(int(value))


def format_decimal(value: float, digits: int = 1) -> str:
    """3.14159 -> '3,1'. Medidas com unidade (MB, GB, segundos) saem com vírgula, como se escreve
    em português. Loss, taxa de aprendizado e perplexidade ficam com ponto, como nos artigos."""
    return f"{value:.{digits}f}".replace(".", ",")


def format_duration(seconds: float) -> str:
    """Segundos -> '1h02m' / '3m07s' / '12s'."""
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _on_macos() -> bool:
    return sys.platform == "darwin"


@contextlib.contextmanager
def keep_awake(enabled: bool = True) -> Iterator[bool]:
    """No macOS, pede ao sistema que não durma por inatividade enquanto o bloco roda.

    Um Mac parado dorme mesmo com um treino rodando, e dormindo o treino congela: uma hora
    de treino pode virar uma noite inteira. O ``caffeinate -i`` segura esse sono; com
    ``-w`` ele vigia este processo e sai junto com ele, então nada fica para trás nem se o
    treino for morto. Fechar a tampa ainda faz o Mac dormir. Entrega ``True`` quando o
    pedido foi aceito; em outros sistemas, ou se o pedido falhar, entrega ``False`` e o
    bloco roda do mesmo jeito.
    """
    helper = None
    if enabled and _on_macos() and os.access(CAFFEINATE, os.X_OK):
        try:
            helper = subprocess.Popen(
                [CAFFEINATE, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            helper.wait(timeout=STARTUP_CHECK)
            helper = None  # já saiu: o pedido não valeu
        except subprocess.TimeoutExpired:
            pass  # continua rodando: é o esperado
        except (OSError, ValueError, subprocess.SubprocessError):
            helper = None  # sem o pedido o trabalho roda do mesmo jeito
    try:
        yield helper is not None
    finally:
        if helper is not None:
            helper.terminate()
            try:
                helper.wait(timeout=5)
            except subprocess.TimeoutExpired:
                helper.kill()
                helper.wait()


class Progress:
    """Barra de progresso de uma linha. Só desenha quando a saída é um terminal."""

    def __init__(self, label: str, enabled: bool = True, width: int = 28) -> None:
        self.label = label
        self.width = width
        self.enabled = enabled
        self._tty = enabled and sys.stderr.isatty()
        self._last_draw = 0.0
        self._started = time.time()
        self._drawn = False
        if enabled and not self._tty:
            print(f"{label}...", file=sys.stderr, flush=True)

    def update(self, done: int, total: int) -> None:
        if not self._tty or total <= 0:
            return
        now = time.time()
        if done < total and now - self._last_draw < 0.1:
            return
        self._last_draw = now
        fraction = min(1.0, done / total)
        filled = int(self.width * fraction)
        bar = "█" * filled + "░" * (self.width - filled)
        elapsed = format_duration(now - self._started)
        sys.stderr.write(f"\r{self.label} {bar} {fraction * 100:5.1f}%  {elapsed} ")
        sys.stderr.flush()
        self._drawn = True

    def close(self) -> None:
        if self._drawn:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self._drawn = False
