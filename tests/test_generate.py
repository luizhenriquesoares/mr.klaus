import pytest
import torch

from mrklaus.config import ModelConfig
from mrklaus.generate import SamplerConfig, generate_tokens, sample_next
from mrklaus.model import MrKlaus

LOGITS = torch.log(torch.tensor([0.5, 0.25, 0.15, 0.07, 0.03]))


def draws(config: SamplerConfig, history=(), n: int = 400):
    generator = torch.Generator().manual_seed(0)
    return [sample_next(LOGITS, list(history), config, generator) for _ in range(n)]


def plain(**overrides) -> SamplerConfig:
    settings = dict(temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0)
    settings.update(overrides)
    return SamplerConfig(**settings)


def test_temperature_zero_is_greedy():
    assert set(draws(plain(temperature=0.0))) == {0}


def test_plain_sampling_follows_the_distribution():
    result = draws(plain(), n=4000)
    assert set(result) == {0, 1, 2, 3, 4}
    assert abs(result.count(0) / 4000 - 0.5) < 0.04


def test_top_k():
    assert set(draws(plain(top_k=1))) == {0}
    assert set(draws(plain(top_k=2))) == {0, 1}


def test_top_p():
    assert set(draws(plain(top_p=0.4))) == {0}  # o mais provável nunca é cortado
    assert set(draws(plain(top_p=0.7))) == {0, 1}
    assert set(draws(plain(top_p=0.8))) == {0, 1, 2}


def test_min_p():
    assert set(draws(plain(min_p=0.4))) == {0, 1}
    assert set(draws(plain(min_p=0.2))) == {0, 1, 2}


def test_repetition_penalty_discourages_recent_tokens():
    without = draws(plain(), n=2000)
    with_penalty = draws(plain(repetition_penalty=5.0), history=[0], n=2000)
    assert with_penalty.count(0) < without.count(0) / 2
    # Fora da janela a penalidade não vale.
    outside = draws(plain(repetition_penalty=5.0, repetition_window=2), history=[0, 3, 4], n=2000)
    assert abs(outside.count(0) - without.count(0)) < 400


def test_sampling_does_not_change_the_input():
    logits = LOGITS.clone()
    sample_next(logits, [0, 1], SamplerConfig(), torch.Generator().manual_seed(0))
    assert torch.equal(logits, LOGITS)


@pytest.fixture(scope="module")
def model() -> MrKlaus:
    torch.manual_seed(0)
    return MrKlaus(ModelConfig(vocab_size=61, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.1))


def test_cache_and_no_cache_generate_the_same_text(model):
    prompt = [1, 2, 3]
    for sampler in (SamplerConfig(temperature=0.0), SamplerConfig()):
        fast = list(generate_tokens(model, prompt, 12, sampler, seed=7))
        slow = list(generate_tokens(model, prompt, 12, sampler, seed=7, use_cache=False))
        assert fast == slow and len(fast) == 12


def test_generation_is_reproducible_and_seed_dependent(model):
    a = list(generate_tokens(model, [5], 15, SamplerConfig(temperature=1.5, top_k=0, top_p=1.0), seed=1))
    b = list(generate_tokens(model, [5], 15, SamplerConfig(temperature=1.5, top_k=0, top_p=1.0), seed=1))
    c = list(generate_tokens(model, [5], 15, SamplerConfig(temperature=1.5, top_k=0, top_p=1.0), seed=2))
    assert a == b and a != c


def test_generation_past_the_context_window(model):
    # 16 de contexto e 70 tokens novos: o cache precisa ser renovado várias vezes.
    tokens = list(generate_tokens(model, list(range(1, 31)), 70, SamplerConfig(), seed=3))
    assert len(tokens) == 70
    assert all(0 <= t < 61 for t in tokens)


def test_stop_tokens_and_training_mode_are_respected(model):
    model.train()
    greedy = list(generate_tokens(model, [1, 2], 6, SamplerConfig(temperature=0.0)))
    assert model.training  # o modo de treino é restaurado depois de gerar
    stopped = list(generate_tokens(model, [1, 2], 6, SamplerConfig(temperature=0.0), stop_ids=[greedy[2]]))
    assert stopped == greedy[: greedy.index(greedy[2])]
    with pytest.raises(ValueError):
        list(generate_tokens(model, [], 5))
    model.eval()
