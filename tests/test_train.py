import csv
import math

import pytest
import torch

from mrklaus import cli
from mrklaus.checkpoint import load_checkpoint, load_model
from mrklaus.config import TrainConfig
from mrklaus.data import TokenDataset, prepare_dataset
from mrklaus.generate import SamplerConfig, generate_tokens
from mrklaus.model import MrKlaus
from mrklaus.train import lr_at, train

# Um modelo minúsculo, para os testes rodarem em segundos na CPU.
MODEL = dict(n_layer=2, n_head=2, n_embd=48, block_size=32)
TRAIN = dict(
    batch_size=8, max_steps=40, eval_every=20, eval_batches=4, log_every=10,
    warmup_steps=5, lr=3e-3, sample_tokens=8, device="cpu", patience=0,
)  # fmt: skip


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory, corpus_dir):
    out = tmp_path_factory.mktemp("dados")
    prepare_dataset([str(corpus_dir)], out, vocab_size=400, val_fraction=0.1, verbose=False)
    return out


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, data_dir):
    out = tmp_path_factory.mktemp("run")
    result = train(str(data_dir), str(out), preset="nano", model_overrides=MODEL, train_overrides=TRAIN, verbose=False)
    return out, result


def test_schedule():
    config = TrainConfig(lr=1.0, min_lr_ratio=0.1, warmup_steps=10, max_steps=110)
    assert lr_at(0, config) == pytest.approx(0.1)
    assert lr_at(9, config) == pytest.approx(1.0)
    assert lr_at(10, config) == pytest.approx(1.0)
    assert lr_at(60, config) == pytest.approx(0.55)
    assert lr_at(110, config) == pytest.approx(0.1)
    assert lr_at(500, config) == pytest.approx(0.1)
    values = [lr_at(step, config) for step in range(10, 111)]
    assert all(a >= b for a, b in zip(values, values[1:]))  # só desce depois do aquecimento
    assert lr_at(0, TrainConfig(lr=1.0, warmup_steps=0, max_steps=10)) == pytest.approx(1.0)


def test_training_learns_and_writes_checkpoints(run_dir):
    out, result = run_dir
    assert result["step"] == 40 and result["stopped"] == "fim dos passos"
    # Sem treino a loss seria ln(400) ≈ 6; em 40 passos ela já tem que ter caído bem.
    assert result["val_loss"] < 5.0 and result["train_loss"] < 5.0
    assert result["best_loss"] == pytest.approx(result["val_loss"])

    rows = list(csv.DictReader(open(out / "log.csv", encoding="utf-8")))
    assert [int(row["step"]) for row in rows] == [20, 40]
    assert float(rows[1]["val_loss"]) < float(rows[0]["val_loss"])

    last = load_checkpoint(out / "last.pt")
    best = load_checkpoint(out / "best.pt")
    assert last["step"] == 40 and last["optimizer"] is not None
    assert best["optimizer"] is None  # o melhor checkpoint guarda só o necessário para gerar
    assert not list(out.glob("*.tmp"))


def test_checkpoint_is_self_contained(run_dir, data_dir):
    out, result = run_dir
    model, tokenizer, data = load_model(out / "best.pt")
    assert not model.training
    assert data["model_config"]["n_embd"] == 48 and data["model_config"]["vocab_size"] == tokenizer.vocab_size
    # O modelo carregado reproduz a loss de validação medida no treino.
    val = TokenDataset(data_dir / "val.bin")
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in val.fixed_batches(8, 32, 4):
            total += model(x, y)[1].item() * len(x)
            count += len(x)
    assert total / count == pytest.approx(result["val_loss"], abs=1e-3)
    ids = list(generate_tokens(model, tokenizer.encode("A casa"), 20, SamplerConfig(), seed=0))
    assert len(ids) <= 20 and isinstance(tokenizer.decode(ids), str)


def test_checkpoints_carry_the_context_generation_starts_from(run_dir, data_dir, tmp_path, monkeypatch, capsys):
    import mrklaus.generate

    out, _ = run_dir
    _, tokenizer, best = load_model(out / "best.pt")
    line_break = tokenizer.encode("\n")
    # O corpus dos testes tem só três documentos: o marcador de fim de documento é raro
    # demais para o modelo aprender o que vem depois dele.
    assert best["start_ids"] == line_break == load_checkpoint(out / "last.pt")["start_ids"]

    seen = []
    original = mrklaus.generate.generate_tokens

    def recording(model, ids, *args, **kwargs):
        seen.append(list(ids))
        return original(model, ids, *args, **kwargs)

    # As amostras mostradas durante o treino partem desse contexto...
    monkeypatch.setattr("mrklaus.train.generate_tokens", recording)
    overrides = {**TRAIN, "max_steps": 10, "eval_every": 5}
    train(str(data_dir), str(tmp_path / "run"), preset="nano", model_overrides=MODEL, train_overrides=overrides, verbose=False)
    assert seen == [line_break, line_break]

    # ...e a geração sem prompt também.
    seen.clear()
    monkeypatch.setattr(mrklaus.generate, "generate_tokens", recording)
    assert cli.main(["generate", "--ckpt", str(out / "best.pt"), "-n", "5", "--device", "cpu"]) == 0
    assert seen == [line_break]

    # Um checkpoint que não traz o contexto parte de uma quebra de linha.
    seen.clear()
    del best["start_ids"]
    torch.save(best, tmp_path / "antigo.pt")
    assert cli.main(["generate", "--ckpt", str(tmp_path / "antigo.pt"), "-n", "5", "--device", "cpu"]) == 0
    assert seen == [line_break]
    capsys.readouterr()


def test_questions_and_answers_from_record_files(run_dir, tmp_path, monkeypatch, capsys):
    import json
    import random

    import mrklaus.generate
    from conftest import WORDS

    rng = random.Random(2)
    folder = tmp_path / "dados"
    folder.mkdir()
    with open(folder / "perguntas.jsonl", "w", encoding="utf-8") as handle:
        for _ in range(150):
            words = [rng.choice(WORDS) for _ in range(30)]
            record = {"instruction": " ".join(words[:8]) + "?", "input": "", "output": " ".join(words[8:]) + "."}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    data, out = str(tmp_path / "processado"), str(tmp_path / "ckpt")
    assert cli.main(["prepare", "-i", str(folder), "-o", data, "--vocab-size", "350"]) == 0
    assert cli.main([
        "train", "--data", data, "--out", out, "--preset", "nano", "--n-layer", "2", "--n-head", "2",
        "--n-embd", "48", "--block-size", "32", "--batch-size", "8", "--max-steps", "12", "--eval-every", "6",
        "--eval-batches", "2", "--log-every", "6", "--device", "cpu",
    ]) == 0  # fmt: skip
    best = out + "/best.pt"
    _, tokenizer, checkpoint = load_model(best)
    # 150 registros curtos: cada um é um documento, e a geração parte do começo de um novo.
    assert checkpoint["start_ids"] == [tokenizer.eot_id]
    # O treino termina mostrando como fazer uma pergunta, em vez de "Era uma vez".
    printed = capsys.readouterr().out
    assert f'mrklaus generate --ckpt {best} --qa --prompt' in printed
    assert f"mrklaus generate --ckpt {best} --qa --interactive" in printed

    seen = []
    original = mrklaus.generate.generate_tokens

    def recording(model, ids, *args, **kwargs):
        seen.append(list(ids))
        return original(model, ids, *args, **kwargs)

    monkeypatch.setattr(mrklaus.generate, "generate_tokens", recording)
    question = "Pergunta: Onde fica a casa?\n\nResposta:"

    # --qa escreve a pergunta como no treino: depois do fim do registro anterior, com os rótulos.
    assert cli.main(["generate", "--ckpt", best, "--qa", "--prompt", " Onde fica a casa? ", "-n", "6", "--device", "cpu"]) == 0
    assert seen.pop() == [tokenizer.eot_id] + tokenizer.encode(question)
    assert capsys.readouterr().out.startswith(question)
    # Sem --qa o prompt segue como texto a continuar; sem prompt, começa um registro novo.
    assert cli.main(["generate", "--ckpt", best, "--prompt", "A casa", "-n", "6", "--device", "cpu"]) == 0
    assert seen.pop() == tokenizer.encode("A casa")
    assert cli.main(["generate", "--ckpt", best, "--qa", "-n", "6", "--device", "cpu"]) == 0
    assert seen.pop() == [tokenizer.eot_id]

    answers = iter(["Quem veio?", "/sair"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cli.main(["generate", "--ckpt", best, "--qa", "--interactive", "-n", "6", "--device", "cpu"]) == 0
    assert seen.pop() == [tokenizer.eot_id] + tokenizer.encode("Pergunta: Quem veio?\n\nResposta:")
    printed = capsys.readouterr().out
    # No modo conversa a pergunta não é repetida: aparece só a resposta, sem espaço sobrando.
    assert "Escreva uma pergunta" in printed and "\nklaus> " in printed and "Pergunta:" not in printed
    assert "klaus>  " not in printed

    # Em um modelo treinado com livros o marcador de fim é raro: a pergunta vai sem ele.
    book, _ = run_dir
    _, book_tokenizer, _ = load_model(book / "best.pt")
    assert cli.main(["generate", "--ckpt", str(book / "best.pt"), "--qa", "--prompt", "Onde fica a casa?", "-n", "6", "--device", "cpu"]) == 0
    assert seen.pop() == book_tokenizer.encode(question) and seen == []
    capsys.readouterr()


def test_existing_run_is_protected(run_dir, data_dir):
    out, _ = run_dir
    with pytest.raises(FileExistsError):
        train(str(data_dir), str(out), preset="nano", model_overrides=MODEL, train_overrides=TRAIN, verbose=False)


def test_resume_continues_from_the_saved_step(run_dir, tmp_path, data_dir):
    import shutil

    out = tmp_path / "copia"
    shutil.copytree(run_dir[0], out)
    done = train(out_dir=str(out), resume=True, verbose=False)
    assert done["stopped"] == "já concluído" and done["step"] == 40

    result = train(out_dir=str(out), resume=True, train_overrides=dict(max_steps=60), verbose=False)
    assert result["step"] == 60
    rows = list(csv.DictReader(open(out / "log.csv", encoding="utf-8")))
    assert [int(row["step"]) for row in rows] == [20, 40, 60]
    assert load_checkpoint(out / "last.pt")["train_config"]["max_steps"] == 60
    with pytest.raises(FileNotFoundError):
        train(out_dir=str(tmp_path / "vazio"), resume=True, verbose=False)


def test_interrupt_saves_state(tmp_path, data_dir, monkeypatch):
    calls = {"n": 0}
    original = TokenDataset.random_batch

    def interrupting(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 7:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TokenDataset, "random_batch", interrupting)
    out = tmp_path / "run"
    result = train(str(data_dir), str(out), preset="nano", model_overrides=MODEL, train_overrides=TRAIN, verbose=False)
    assert result["stopped"] == "interrompido" and result["step"] == 7
    assert load_checkpoint(out / "last.pt")["step"] == 7
    monkeypatch.undo()
    resumed = train(out_dir=str(out), resume=True, verbose=False)
    assert resumed["step"] == 40


def test_interrupted_command_does_not_report_success(tmp_path, data_dir, monkeypatch, capsys):
    calls = {"n": 0}
    original = TokenDataset.random_batch

    def interrupting(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 3:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TokenDataset, "random_batch", interrupting)
    out = tmp_path / "run"
    command = [
        "train", "--data", str(data_dir), "--out", str(out), "--preset", "nano", "--n-layer", "2", "--n-head", "2",
        "--n-embd", "48", "--block-size", "32", "--batch-size", "8", "--max-steps", "12", "--eval-every", "6",
        "--eval-batches", "2", "--device", "cpu",
    ]  # fmt: skip
    # Em "mrklaus train && mrklaus generate", parar o treino com Ctrl+C para a fila toda.
    assert cli.main(command) == 130
    printed = capsys.readouterr().out
    assert "Interrompido" in printed and "--resume" in printed
    assert load_checkpoint(out / "last.pt")["step"] == 3
    # Retomado e levado até o fim, o mesmo comando termina com sucesso.
    monkeypatch.undo()
    assert cli.main(command + ["--resume"]) == 0
    assert load_checkpoint(out / "last.pt")["step"] == 12


def test_early_stopping(tmp_path, data_dir):
    # Com taxa de aprendizado zero nada melhora depois da primeira avaliação.
    overrides = {**TRAIN, "lr": 1e-12, "max_steps": 200, "eval_every": 5, "patience": 2, "sample_tokens": 0}
    result = train(str(data_dir), str(tmp_path / "run"), preset="nano", model_overrides=MODEL, train_overrides=overrides, verbose=False)
    assert result["stopped"] == "parada antecipada"
    assert result["step"] < 200


def test_gradient_accumulation_and_dropout_choice(tmp_path, data_dir):
    overrides = {**TRAIN, "batch_size": 2, "grad_accum": 4, "max_steps": 20, "eval_every": 20}
    result = train(str(data_dir), str(tmp_path / "a"), preset="nano", model_overrides=MODEL, train_overrides=overrides, verbose=False)
    assert math.isfinite(result["val_loss"]) and result["val_loss"] < 6.0
    automatic = load_checkpoint(tmp_path / "a" / "last.pt")["model_config"]["dropout"]
    assert automatic == 0.2  # corpus pequeno: dropout alto
    train(str(data_dir), str(tmp_path / "b"), preset="nano", model_overrides=MODEL, train_overrides=overrides, dropout=0.0, verbose=False)
    assert load_checkpoint(tmp_path / "b" / "last.pt")["model_config"]["dropout"] == 0.0


def test_batch_shrinks_when_memory_runs_out(tmp_path, data_dir, monkeypatch, capsys):
    original = MrKlaus.forward

    def forward(self, idx, *args, **kwargs):
        if self.training and idx.shape[0] > 2:  # finge um aparelho onde só cabem 2 sequências
            raise RuntimeError("MPS backend out of memory (MPS allocated: 8.90 GB, max allowed: 9.07 GB).")
        return original(self, idx, *args, **kwargs)

    monkeypatch.setattr(MrKlaus, "forward", forward)
    overrides = {**TRAIN, "max_steps": 10, "eval_every": 10}
    out = tmp_path / "run"
    result = train(str(data_dir), str(out), preset="nano", model_overrides=MODEL, train_overrides=overrides)
    # 8 -> 4 -> 2 sequências por lote, com acúmulos para o passo continuar vendo 8.
    assert (result["batch_size"], result["grad_accum"]) == (2, 4)
    assert result["step"] == 10 and math.isfinite(result["val_loss"])
    assert capsys.readouterr().out.count("Faltou memória") == 2
    # O lote menor fica gravado: quem retomar o treino já começa com ele.
    saved = load_checkpoint(out / "last.pt")["train_config"]
    assert (saved["batch_size"], saved["grad_accum"]) == (2, 4)


def test_out_of_memory_with_the_smallest_batch_is_an_error(tmp_path, data_dir, monkeypatch, capsys):
    calls = {"n": 0}

    def forward(self, idx, *args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB.")

    monkeypatch.setattr(MrKlaus, "forward", forward)
    with pytest.raises(RuntimeError, match="out of memory"):
        train(str(data_dir), str(tmp_path / "a"), preset="nano", model_overrides=MODEL, train_overrides=TRAIN, verbose=False)
    assert calls["n"] == 4  # tentou com 8, 4, 2 e 1 sequências antes de desistir

    # Pela linha de comando vira uma mensagem dizendo o que fazer, sem traceback.
    code = cli.main([
        "train", "--data", str(data_dir), "--out", str(tmp_path / "b"), "--preset", "nano", "--n-layer", "2",
        "--n-head", "2", "--n-embd", "48", "--block-size", "32", "--batch-size", "2", "--device", "cpu",
    ])  # fmt: skip
    assert code == 1 and "faltou memória" in capsys.readouterr().err


def test_other_errors_are_not_mistaken_for_missing_memory(tmp_path, data_dir, monkeypatch):
    calls = {"n": 0}

    def forward(self, idx, *args, **kwargs):
        calls["n"] += 1
        raise RuntimeError("erro de outra natureza")

    monkeypatch.setattr(MrKlaus, "forward", forward)
    with pytest.raises(RuntimeError, match="outra natureza"):
        train(str(data_dir), str(tmp_path / "a"), preset="nano", model_overrides=MODEL, train_overrides=TRAIN, verbose=False)
    assert calls["n"] == 1  # sem novas tentativas


def test_fine_tuning_from_a_checkpoint(run_dir, tmp_path, data_dir, corpus_text):
    out, base = run_dir
    overrides = {**TRAIN, "max_steps": 20, "eval_every": 20, "lr": 1e-3}
    result = train(str(data_dir), str(tmp_path / "ft"), init_from=str(out / "best.pt"), train_overrides=overrides, verbose=False)
    # Partindo de pesos treinados, a loss já começa (e termina) abaixo de um modelo novo.
    assert result["val_loss"] < base["val_loss"] + 0.05
    assert load_checkpoint(tmp_path / "ft" / "last.pt")["model_config"]["n_embd"] == 48

    # Dados preparados com outro tokenizer não servem para este checkpoint.
    other = tmp_path / "outro_tokenizer"
    source = tmp_path / "t.txt"
    source.write_text(corpus_text, encoding="utf-8")
    prepare_dataset([str(source)], other, vocab_size=300, verbose=False)
    with pytest.raises(ValueError, match="tokenizer"):
        train(str(other), str(tmp_path / "ft2"), init_from=str(out / "best.pt"), train_overrides=overrides, verbose=False)


def test_context_larger_than_the_data(tmp_path, corpus_text):
    source = tmp_path / "t.txt"
    source.write_text(corpus_text[:200], encoding="utf-8")
    meta = prepare_dataset([str(source)], tmp_path / "d", vocab_size=300, val_fraction=0.0, verbose=False)
    assert meta["train_tokens"] < 256  # menos que o contexto do preset small
    with pytest.raises(ValueError, match="contexto"):
        train(str(tmp_path / "d"), str(tmp_path / "r"), preset="small", train_overrides=dict(device="cpu"), verbose=False)


def test_command_line_end_to_end(tmp_path, corpus_dir, capsys, monkeypatch):
    data, out = str(tmp_path / "processado"), str(tmp_path / "ckpt")
    assert cli.main(["prepare", "-i", str(corpus_dir), "-o", data, "--vocab-size", "350"]) == 0
    assert cli.main([
        "train", "--data", data, "--out", out, "--preset", "nano", "--n-layer", "2", "--n-head", "2",
        "--n-embd", "48", "--block-size", "32", "--batch-size", "8", "--max-steps", "12", "--eval-every", "6",
        "--eval-batches", "2", "--log-every", "6", "--device", "cpu", "--dropout", "0.1", "--n-kv-head", "1",
    ]) == 0  # fmt: skip
    assert '--prompt "Era uma vez"' in capsys.readouterr().out

    best = out + "/best.pt"
    assert cli.main(["generate", "--ckpt", best, "--prompt", "A casa", "-n", "12", "--seed", "1", "--device", "cpu"]) == 0
    first = capsys.readouterr().out
    assert first.startswith("A casa")
    cli.main(["generate", "--ckpt", best, "--prompt", "A casa", "-n", "12", "--seed", "1", "--device", "cpu"])
    assert capsys.readouterr().out == first  # mesma semente, mesmo texto

    assert cli.main(["generate", "--ckpt", best, "-n", "5", "--num-samples", "2", "--device", "cpu"]) == 0
    assert capsys.readouterr().out.count("--- amostra") == 2

    assert cli.main(["info", "--ckpt", best]) == 0
    info = capsys.readouterr().out
    assert "2 camadas" in info and "1 de chave/valor" in info and "dropout 0.1" in info

    # Reaproveitar o tokenizer de um checkpoint ao preparar textos novos.
    assert cli.main(["prepare", "-i", str(corpus_dir / "a.txt"), "-o", str(tmp_path / "novo"), "--tokenizer", best]) == 0
    capsys.readouterr()

    # Erros de uso viram mensagem e código de saída 1, sem traceback.
    assert cli.main(["train", "--data", data, "--out", out, "--device", "cpu"]) == 1
    assert cli.main(["generate", "--ckpt", str(tmp_path / "nada.pt")]) == 1
    assert "Erro:" in capsys.readouterr().err

    answers = iter(["O livro", "/sair"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cli.main(["generate", "--ckpt", best, "-n", "5", "--interactive", "--device", "cpu"]) == 0
    assert "O livro" in capsys.readouterr().out


def test_bench(capsys):
    from mrklaus.bench import bench

    rows = bench(["nano"], device_name="cpu", steps=1)
    assert rows[0]["preset"] == "nano" and rows[0]["tokens_per_s"] > 0
    assert "nano" in capsys.readouterr().out
