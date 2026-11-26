import pytest

from mrklaus.config import PRESETS, ModelConfig, estimate_training_memory_gb, fit_batch_to_memory, halve_batch
from mrklaus.device import is_out_of_memory

# Pico de memória medido em CPU (dois passos de treino, vocabulário de 4096, dropout 0.1).
# Colunas: preset, lote, parâmetros do modelo, GB medidos.
MEASURED = [
    ("nano", 32, 1_328_512, 1.39),
    ("nano", 8, 1_328_512, 0.87),
    ("small", 32, 12_195_456, 4.99),
    ("small", 8, 12_195_456, 1.84),
    ("base", 16, 27_403_776, 7.59),
    ("base", 4, 27_403_776, 2.69),
    ("large", 4, 88_101_120, 8.83),
    ("large", 1, 88_101_120, 3.42),
]


def config_of(preset: str, **overrides) -> ModelConfig:
    return ModelConfig(**{"vocab_size": 4096, **PRESETS[preset]["model"], **overrides})


@pytest.mark.parametrize("preset, batch, n_params, measured", MEASURED)
def test_estimate_is_close_to_what_was_measured(preset, batch, n_params, measured):
    estimate = estimate_training_memory_gb(config_of(preset), batch, n_params)
    # Pode errar um pouco para cima (sobra memória), nunca para baixo (faltaria).
    assert measured <= estimate <= measured * 1.10


def test_estimate_grows_with_everything_that_costs_memory():
    base = config_of("small")
    n_params = 12_195_456
    reference = estimate_training_memory_gb(base, 16, n_params)
    assert estimate_training_memory_gb(base, 32, n_params) > reference
    assert estimate_training_memory_gb(config_of("small", n_layer=12), 16, n_params) > reference
    assert estimate_training_memory_gb(config_of("small", n_embd=768, n_head=12), 16, n_params) > reference
    assert estimate_training_memory_gb(config_of("small", vocab_size=16384), 16, n_params) > reference
    assert estimate_training_memory_gb(base, 16, 10 * n_params) > reference


def test_long_contexts_cost_more_on_the_apple_gpu():
    # Mesma quantidade de tokens por lote, contexto quatro vezes maior.
    short, long = config_of("small", block_size=256), config_of("small", block_size=1024)
    n_params = 12_195_456
    cpu_short = estimate_training_memory_gb(short, 16, n_params, "cpu")
    cpu_long = estimate_training_memory_gb(long, 4, n_params, "cpu")
    assert cpu_long == pytest.approx(cpu_short)  # na CPU a atenção roda em blocos
    extra_short = estimate_training_memory_gb(short, 16, n_params, "mps") - cpu_short
    extra_long = estimate_training_memory_gb(long, 4, n_params, "mps") - cpu_long
    assert extra_short > 0 and extra_long == pytest.approx(4 * extra_short)
    assert estimate_training_memory_gb(short, 16, n_params, "cuda") == cpu_short


def test_halve_batch_never_shrinks_the_step():
    assert halve_batch(32, 1) == (16, 2)
    assert halve_batch(4, 8) == (2, 16)
    assert halve_batch(6, 1) == (3, 2)
    assert halve_batch(3, 2) == (1, 6)
    assert halve_batch(5, 3) == (2, 8)  # 15 sequências viram 16: arredonda para cima
    assert halve_batch(1, 4) == (1, 4)


@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_fit_batch_to_memory(preset, device_type):
    config = config_of(preset)
    n_params = {"nano": 1_328_512, "small": 12_195_456, "base": 27_403_776, "large": 88_101_120}[preset]
    batch = PRESETS[preset]["train"]["batch_size"]
    accum = PRESETS[preset]["train"]["grad_accum"]
    previous = None
    for memory_gb in (4, 8, 16, 24, 32, 64, 128):
        budget = memory_gb * 0.35
        fitted_batch, fitted_accum = fit_batch_to_memory(config, batch, accum, n_params, budget, device_type)
        assert fitted_batch * fitted_accum == batch * accum  # o passo enxerga as mesmas sequências
        assert 1 <= fitted_batch <= batch
        fits = estimate_training_memory_gb(config, fitted_batch, n_params, device_type) <= budget
        assert fits or fitted_batch == 1
        if fitted_batch < batch:
            # Não reduziu mais do que precisava: o dobro do lote não caberia.
            assert estimate_training_memory_gb(config, 2 * fitted_batch, n_params, device_type) > budget
        if previous is not None:
            assert fitted_batch >= previous  # mais memória nunca dá um lote menor
        previous = fitted_batch
    assert previous == batch  # com memória de sobra o preset fica como é


def test_the_default_preset_runs_whole_on_a_16_gb_mac_and_smaller_on_8_gb():
    config = config_of("small")
    assert fit_batch_to_memory(config, 32, 1, 12_195_456, 16 * 0.35, "mps") == (32, 1)
    assert fit_batch_to_memory(config, 32, 1, 12_195_456, 8 * 0.35, "mps") == (8, 4)


def test_out_of_memory_errors_are_recognized():
    assert is_out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 8.9 GB, max allowed: 9.07 GB)."))
    assert is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB."))
    assert is_out_of_memory(RuntimeError("[enforce fail at alloc_cpu.cpp:118] DefaultCPUAllocator: can't allocate memory"))
    assert is_out_of_memory(MemoryError())
    assert not is_out_of_memory(RuntimeError("shape mismatch"))
    assert not is_out_of_memory(ValueError("out of memory"))
