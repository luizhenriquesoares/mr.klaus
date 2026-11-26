"""Os mesmos cuidados dos outros testes, agora na GPU deste aparelho.

Os demais testes rodam na CPU. Estes conferem que a GPU (a da Apple, via MPS, ou
uma NVIDIA) chega aos mesmos números que a CPU e que o treino completo funciona
nela. Em um aparelho sem GPU eles são pulados.

Para conferir os próprios testes em qualquer máquina, dá para forçar o aparelho:

    MRKLAUS_TEST_DEVICE=cpu pytest tests/test_gpu.py
"""

import math
import os

import pytest
import torch

from mrklaus.bench import bench
from mrklaus.checkpoint import load_model
from mrklaus.config import ModelConfig
from mrklaus.data import prepare_dataset
from mrklaus.device import memory_budget_gb, memory_in_use, mps_available, total_memory_gb, usable_precision
from mrklaus.generate import SamplerConfig, generate_tokens
from mrklaus.model import MrKlaus
from mrklaus.train import train


def _gpu_name():
    forced = os.environ.get("MRKLAUS_TEST_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if mps_available():
        return "mps"
    return None


GPU = _gpu_name()
pytestmark = pytest.mark.skipif(GPU is None, reason="este aparelho não tem GPU (MPS ou CUDA)")

VARIANTS = {
    "padrão": dict(),
    "gqa": dict(n_kv_head=2),
    "sem_qk_norm": dict(qk_norm=False),
}


def pair(**overrides):
    """O mesmo modelo, com os mesmos pesos, na CPU e na GPU."""
    torch.manual_seed(0)
    settings = dict(vocab_size=97, block_size=24, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    settings.update(overrides)
    on_cpu = MrKlaus(ModelConfig(**settings))
    on_gpu = MrKlaus(ModelConfig(**settings))
    on_gpu.load_state_dict(on_cpu.state_dict())
    return on_cpu, on_gpu.to(GPU)


def tokens(size: int = 2, length: int = 24) -> torch.Tensor:
    return torch.randint(0, 97, (size, length), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("name", VARIANTS)
def test_gpu_and_cpu_give_the_same_logits(name):
    on_cpu, on_gpu = pair(**VARIANTS[name])
    idx = tokens()
    targets = idx.roll(-1, dims=1)
    expected, expected_loss = on_cpu(idx, targets)
    # Com gradiente (o caminho do treino) e sem (o da geração): a GPU pode usar
    # implementações diferentes da atenção em cada caso.
    logits, loss = on_gpu(idx.to(GPU), targets.to(GPU))
    assert torch.allclose(logits.cpu(), expected, atol=1e-3)
    assert loss.item() == pytest.approx(expected_loss.item(), abs=1e-3)
    on_gpu.eval()
    with torch.no_grad():
        logits, loss = on_gpu(idx.to(GPU), targets.to(GPU))
    assert torch.allclose(logits.cpu(), expected, atol=1e-3)
    assert loss.item() == pytest.approx(expected_loss.item(), abs=1e-3)


def test_gpu_and_cpu_give_the_same_gradients():
    on_cpu, on_gpu = pair()
    idx = tokens()
    targets = idx.roll(-1, dims=1)
    on_cpu(idx, targets)[1].backward()
    on_gpu(idx.to(GPU), targets.to(GPU))[1].backward()
    for (name, expected), got in zip(on_cpu.named_parameters(), on_gpu.parameters()):
        assert got.grad is not None, name
        assert torch.allclose(got.grad.cpu(), expected.grad, atol=1e-4, rtol=1e-2), name


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("pieces", [[1] * 24, [5, 1, 1, 7, 10]])
def test_kv_cache_on_the_gpu(name, pieces):
    _, model = pair(**VARIANTS[name])
    model.eval()
    idx = tokens().to(GPU)
    with torch.no_grad():
        full, _ = model(idx)
        cache = model.new_cache()
        outputs = []
        position = 0
        for size in pieces:
            outputs.append(model(idx[:, position : position + size], cache=cache)[0])
            position += size
    assert torch.allclose(torch.cat(outputs, dim=1), full, atol=1e-3)


def test_memorizes_a_small_batch_on_the_gpu():
    _, model = pair(n_layer=2)
    model.train()
    idx = tokens(size=4).to(GPU)
    x, y = idx[:, :-1], idx[:, 1:]
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95), torch.device(GPU).type)
    first = None
    for _ in range(150):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.2 < first


def test_training_and_generation_on_the_gpu(tmp_path, corpus_dir):
    data = tmp_path / "dados"
    prepare_dataset([str(corpus_dir)], data, vocab_size=400, val_fraction=0.1, verbose=False)
    out = tmp_path / "run"
    result = train(
        str(data),
        str(out),
        preset="nano",
        model_overrides=dict(n_layer=2, n_head=2, n_embd=48, block_size=32),
        train_overrides=dict(
            batch_size=8, max_steps=40, eval_every=20, eval_batches=4, log_every=10,
            warmup_steps=5, lr=3e-3, sample_tokens=8, device=GPU, patience=0,
        ),  # fmt: skip
        verbose=False,
    )
    assert result["device"] == torch.device(GPU).type and result["step"] == 40
    # Sem treino a loss seria ln(400) ≈ 6.
    assert math.isfinite(result["val_loss"]) and result["val_loss"] < 5.0

    model, tokenizer, _ = load_model(out / "best.pt", device=GPU)
    prompt = tokenizer.encode("A casa")
    # Mais tokens do que o contexto de 32: passa pela renovação do cache.
    ids = list(generate_tokens(model, prompt, 60, SamplerConfig(), seed=0))
    assert len(ids) == 60
    assert all(0 <= token < tokenizer.vocab_size for token in ids)
    assert isinstance(tokenizer.decode(ids), str)
    # Geração gulosa: com e sem cache KV o texto é o mesmo.
    greedy = SamplerConfig(temperature=0.0, repetition_penalty=1.0)
    cached = list(generate_tokens(model, prompt, 20, greedy, seed=0))
    plain = list(generate_tokens(model, prompt, 20, greedy, seed=0, use_cache=False))
    assert cached == plain


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_mixed_precision_is_used_only_where_it_works(precision):
    device = torch.device(GPU)
    chosen = usable_precision(device, precision)
    assert chosen in (precision, "fp32")
    if chosen == "fp32":
        pytest.skip(f"{precision} não funciona neste aparelho; o treino usaria fp32")
    _, model = pair()
    idx = tokens().to(GPU)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    try:
        with torch.autocast(device_type=device.type, dtype=dtype):
            _, loss = model(idx, idx.roll(-1, dims=1))
        loss.backward()
    except RuntimeError as error:
        pytest.fail(f"usable_precision aceitou {precision}, mas o modelo não roda com ela: {error}")
    assert loss.dtype == torch.float32 and math.isfinite(loss.item())


def test_memory_numbers_on_the_gpu():
    device = torch.device(GPU)
    total = total_memory_gb(device)
    assert total is not None and total > 0.5
    assert 0 < memory_budget_gb(device) < total
    _, model = pair()
    model(tokens().to(GPU))
    used = memory_in_use(device)
    assert used is not None and used >= 0


def test_bench_on_the_gpu():
    rows = bench(["nano"], device_name=GPU, steps=1, verbose=False)
    assert "error" not in rows[0]
    assert rows[0]["tokens_per_s"] > 0 and rows[0]["batch_size"] >= 1
