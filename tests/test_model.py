import math

import pytest
import torch

from mrklaus.config import PRESETS, ModelConfig
from mrklaus.model import MrKlaus, RMSNorm, apply_rope, build_rope_cache

VARIANTS = {
    "padrão": dict(),
    "gqa": dict(n_kv_head=2),
    "uma_cabeça_kv": dict(n_kv_head=1),
    "sem_qk_norm": dict(qk_norm=False),
    "sem_pesos_compartilhados": dict(tie_weights=False),
}


def tiny(**overrides) -> MrKlaus:
    torch.manual_seed(0)
    settings = dict(vocab_size=97, block_size=24, n_layer=3, n_head=4, n_embd=32, dropout=0.0)
    settings.update(overrides)
    return MrKlaus(ModelConfig(**settings)).eval()


def batch(model: MrKlaus, size: int = 2, length: int = 24) -> torch.Tensor:
    return torch.randint(0, model.config.vocab_size, (size, length), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("name", VARIANTS)
def test_shapes_and_initial_loss(name):
    model = tiny(**VARIANTS[name])
    idx = batch(model)
    targets = batch(model).roll(-1, dims=1)  # o alvo de cada posição é o token seguinte
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 24, 97)
    # No início o modelo não sabe nada: a loss deve ficar perto de ln(vocabulário).
    assert abs(loss.item() - math.log(97)) < 0.3
    last, none = model(idx, last_only=True)
    assert last.shape == (2, 1, 97) and none is None
    assert torch.allclose(last[:, 0], logits[:, -1], atol=1e-5)


@pytest.mark.parametrize("name", VARIANTS)
def test_future_tokens_do_not_change_the_past(name):
    model = tiny(**VARIANTS[name])
    idx = batch(model)
    changed = idx.clone()
    changed[:, 15:] = (changed[:, 15:] + 1) % model.config.vocab_size
    a, _ = model(idx)
    b, _ = model(changed)
    assert torch.allclose(a[:, :15], b[:, :15], atol=1e-5)
    assert not torch.allclose(a[:, 15:], b[:, 15:], atol=1e-5)


@pytest.mark.parametrize("name", VARIANTS)
@pytest.mark.parametrize("pieces", [[24], [1] * 24, [5, 1, 1, 7, 10], [12, 12]])
def test_kv_cache_gives_the_same_logits(name, pieces):
    model = tiny(**VARIANTS[name])
    idx = batch(model)
    full, _ = model(idx)
    cache = model.new_cache()
    outputs = []
    position = 0
    for size in pieces:
        logits, _ = model(idx[:, position : position + size], cache=cache)
        outputs.append(logits)
        position += size
    assert cache.length == 24
    assert torch.allclose(torch.cat(outputs, dim=1), full, atol=1e-4)


def test_context_limit_is_enforced():
    model = tiny()
    with pytest.raises(ValueError):
        model(batch(model, length=25))
    cache = model.new_cache()
    model(batch(model, length=20), cache=cache)
    with pytest.raises(ValueError):
        model(batch(model, length=5), cache=cache)


def test_rope_depends_only_on_relative_position():
    cos, sin = build_rope_cache(64, 16)
    q = torch.randn(16)
    k = torch.randn(16)

    def score(m: int, n: int) -> float:
        return float(apply_rope(q, cos[m], sin[m]) @ apply_rope(k, cos[n], sin[n]))

    assert score(3, 1) == pytest.approx(score(40, 38), abs=1e-4)
    assert score(10, 10) == pytest.approx(float(q @ k), abs=1e-4)
    assert score(3, 1) != pytest.approx(score(3, 2), abs=1e-4)
    # Girar não muda o tamanho do vetor.
    assert float(apply_rope(q, cos[7], sin[7]).norm()) == pytest.approx(float(q.norm()), abs=1e-4)


def test_rmsnorm():
    norm = RMSNorm(8)
    x = torch.randn(4, 8) * 50
    y = norm(x)
    assert torch.allclose(y.pow(2).mean(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(norm(x * 3), y, atol=1e-4)  # invariante à escala


def test_weight_tying_and_parameter_count():
    tied = tiny()
    untied = tiny(tie_weights=False)
    assert tied.lm_head.weight is tied.tok_emb.weight
    assert untied.num_parameters() - tied.num_parameters() == 97 * 32
    assert tiny(n_kv_head=1).num_parameters() < tied.num_parameters()
    state = tied.state_dict()
    assert not any(key.startswith("rope") for key in state)  # tabelas não vão para o checkpoint


def test_presets_have_the_advertised_size():
    sizes = {name: MrKlaus(ModelConfig(vocab_size=4096, **PRESETS[name]["model"])).num_parameters() for name in ("nano", "small", "base")}
    assert 1.0e6 < sizes["nano"] < 2.0e6
    assert 10e6 < sizes["small"] < 14e6
    assert 25e6 < sizes["base"] < 35e6


def test_optimizer_groups():
    model = tiny()
    optimizer = model.configure_optimizer(1e-3, 0.1, (0.9, 0.95), "cpu")
    decay, no_decay = optimizer.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() < 2 for p in no_decay["params"])
    counted = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    assert counted == model.num_parameters()


def test_invalid_configs():
    for bad in (dict(n_embd=30, n_head=4), dict(n_head=4, n_kv_head=3), dict(n_embd=12, n_head=4), dict(dropout=1.5)):
        with pytest.raises(ValueError):
            ModelConfig(**bad)
    config = ModelConfig.from_dict({**ModelConfig().to_dict(), "campo_de_versao_futura": 1})
    assert config == ModelConfig()


def test_mixed_precision_forward_and_backward():
    model = tiny(n_kv_head=2).train()
    idx = batch(model)
    try:
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            _, loss = model(idx, idx)
    except RuntimeError as error:  # CPU sem suporte a bfloat16
        pytest.skip(str(error))
    loss.backward()
    assert loss.dtype == torch.float32 and math.isfinite(loss.item())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_can_memorize_a_small_batch():
    model = tiny(n_layer=2).train()
    idx = batch(model, size=4)
    x, y = idx[:, :-1], idx[:, 1:]
    optimizer = model.configure_optimizer(3e-3, 0.0, (0.9, 0.95), "cpu")
    first = None
    for _ in range(150):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert loss.item() < 0.2 < first
