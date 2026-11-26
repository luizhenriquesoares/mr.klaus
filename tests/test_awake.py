"""Manter o Mac acordado durante o treino (``keep_awake``).

Em Linux não existe ``caffeinate``: os testes trocam o programa por um de mentira, que
anota como foi chamado. O último teste só roda em um Mac e confere o programa de verdade.
"""

import contextlib
import os
import re
import subprocess
import sys
import time

import pytest

from mrklaus import cli, utils
from mrklaus import train as train_module
from mrklaus.data import prepare_dataset
from mrklaus.utils import keep_awake


def _fake_caffeinate(tmp_path, monkeypatch, body="exec sleep 30", macos=True):
    """Instala um ``caffeinate`` de mentira; devolve onde ele anota os argumentos e o próprio número."""
    called = tmp_path / "chamada.txt"
    number = tmp_path / "numero.txt"
    tool = tmp_path / "caffeinate"
    tool.write_text(f'#!/bin/sh\necho "$@" > "{called}"\necho $$ > "{number}"\n{body}\n', encoding="utf-8")
    tool.chmod(0o755)
    monkeypatch.setattr(utils, "CAFFEINATE", str(tool))
    monkeypatch.setattr(utils, "_on_macos", lambda: macos)
    return called, number


def _wait_for(path, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8").strip()
        time.sleep(0.02)
    raise AssertionError(f"{path.name} não apareceu")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_macos_is_asked_not_to_sleep_while_the_block_runs(tmp_path, monkeypatch):
    called, number = _fake_caffeinate(tmp_path, monkeypatch)
    with keep_awake() as awake:
        assert awake is True
        # Sono por inatividade (-i), vigiando este processo (-w): se ele morrer, o pedido cai junto.
        assert _wait_for(called) == f"-i -w {os.getpid()}"
        helper = int(_wait_for(number))
        assert _alive(helper)
    assert not _alive(helper)  # terminou junto com o bloco


def test_the_request_ends_even_when_the_block_fails(tmp_path, monkeypatch):
    _, number = _fake_caffeinate(tmp_path, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        with keep_awake():
            helper = int(_wait_for(number))
            raise KeyboardInterrupt
    assert not _alive(helper)


def test_nothing_happens_outside_macos_or_when_turned_off(tmp_path, monkeypatch):
    called, _ = _fake_caffeinate(tmp_path, monkeypatch, macos=False)
    with keep_awake() as awake:
        assert awake is False
    monkeypatch.setattr(utils, "_on_macos", lambda: True)
    with keep_awake(False) as awake:
        assert awake is False
    assert not called.exists()


def test_a_request_that_fails_does_not_stop_the_work(tmp_path, monkeypatch):
    # O programa sai na hora com erro: o bloco roda, e ninguém diz que o Mac vai ficar acordado.
    _fake_caffeinate(tmp_path, monkeypatch, body="exit 64")
    monkeypatch.setattr(utils, "STARTUP_CHECK", 30.0)  # a espera acaba assim que o programa sai
    with keep_awake() as awake:
        assert awake is False
    # Não existe.
    monkeypatch.setattr(utils, "CAFFEINATE", str(tmp_path / "sumiu"))
    with keep_awake() as awake:
        assert awake is False
    # Existe, mas não roda (o interpretador da primeira linha não existe).
    broken = tmp_path / "quebrado"
    broken.write_text("#!/nao/existe\n", encoding="utf-8")
    broken.chmod(0o755)
    monkeypatch.setattr(utils, "CAFFEINATE", str(broken))
    with keep_awake() as awake:
        assert awake is False


def test_training_from_the_command_line_keeps_the_mac_awake(tmp_path, corpus_dir, monkeypatch, capsys):
    asked = []

    @contextlib.contextmanager
    def fake_keep_awake(enabled=True):
        asked.append(enabled)
        yield enabled

    monkeypatch.setattr(train_module, "keep_awake", fake_keep_awake)
    data = tmp_path / "dados"
    prepare_dataset([str(corpus_dir)], data, vocab_size=400, val_fraction=0.1, verbose=False)
    command = [
        "train", "--data", str(data), "--preset", "nano", "--n-layer", "2", "--n-head", "2", "--n-embd", "48",
        "--block-size", "32", "--batch-size", "8", "--max-steps", "6", "--eval-every", "6", "--eval-batches", "2",
        "--sample-tokens", "0", "--device", "cpu",
    ]  # fmt: skip
    assert cli.main(command + ["--out", str(tmp_path / "acordado")]) == 0
    printed = capsys.readouterr().out
    assert asked == [True]
    assert "O Mac não dorme sozinho enquanto o treino roda." in printed
    assert printed.index("O Mac não dorme sozinho") < printed.index("passo      1/6")  # faz parte do cabeçalho

    # Com --allow-sleep nada é pedido, e o aviso não aparece.
    assert cli.main(command + ["--out", str(tmp_path / "dormindo"), "--allow-sleep"]) == 0
    assert asked == [True, False]
    assert "não dorme" not in capsys.readouterr().out

    # Quem chama train() de um programa decide: o padrão é não pedir nada.
    train_module.train(
        str(data),
        str(tmp_path / "biblioteca"),
        preset="nano",
        model_overrides=dict(n_layer=2, n_head=2, n_embd=48, block_size=32),
        train_overrides=dict(batch_size=8, max_steps=2, device="cpu"),
        verbose=False,
    )
    assert asked == [True, False, False]


@pytest.mark.skipif(sys.platform != "darwin", reason="confere o caffeinate de verdade, que só existe no macOS")
def test_the_real_caffeinate_holds_the_mac_awake(monkeypatch):
    started = []
    real_popen = subprocess.Popen

    def remembering_popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    def holds_the_mac_awake(pid: int) -> bool:
        """O macOS lista quem segura o sono: "pid 123(caffeinate): ... PreventUserIdleSystemSleep ..."."""
        result = real_popen(["pmset", "-g", "assertions"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        listing, _ = result.communicate(timeout=20)
        if result.returncode != 0:
            pytest.skip("o pmset não respondeu neste Mac")
        return any(re.search(rf"\b{pid}\b.*caffeinate", line) for line in listing.splitlines())

    monkeypatch.setattr(utils.subprocess, "Popen", remembering_popen)
    with keep_awake() as awake:
        assert awake is True, "o caffeinate não ficou rodando"
        helper = started[0].pid
        end = time.time() + 5
        while not holds_the_mac_awake(helper):
            assert time.time() < end, "o macOS não registrou o pedido do caffeinate"
            time.sleep(0.2)
    assert not _alive(helper)
    end = time.time() + 5
    while holds_the_mac_awake(helper):  # o pedido sai junto com o bloco
        assert time.time() < end, "o pedido do caffeinate continuou depois do bloco"
        time.sleep(0.2)
