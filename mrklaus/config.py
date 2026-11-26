"""Configurações do modelo e do treino, e os tamanhos prontos (presets)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional, Tuple


@dataclass
class ModelConfig:
    """Arquitetura do transformer."""

    vocab_size: int = 4096
    block_size: int = 256  # contexto máximo, em tokens
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: Optional[int] = None  # GQA: cabeças de chave/valor. None = igual a n_head
    n_embd: int = 384
    mlp_hidden: Optional[int] = None  # None = 8/3 * n_embd (padrão do SwiGLU)
    dropout: float = 0.1
    qk_norm: bool = True  # normaliza consultas e chaves antes da atenção
    tie_weights: bool = True  # embedding de entrada e camada de saída dividem os pesos
    rope_base: float = 10000.0
    norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.mlp_hidden is None:
            # 8/3 mantém o SwiGLU com o mesmo número de parâmetros de um MLP 4x comum.
            self.mlp_hidden = _round_up(int(self.n_embd * 8 / 3), 32)
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) precisa ser divisível por n_head ({self.n_head}).")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(f"n_head ({self.n_head}) precisa ser divisível por n_kv_head ({self.n_kv_head}).")
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("A dimensão de cada cabeça (n_embd / n_head) precisa ser par por causa do RoPE.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout precisa estar entre 0 e 1.")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        return cls(**_known_fields(cls, data))


@dataclass
class TrainConfig:
    """Hiperparâmetros do treino."""

    data_dir: str = "processado"
    out_dir: str = "checkpoints/mrklaus"
    preset: str = "small"
    max_steps: int = 5000
    batch_size: int = 32
    grad_accum: int = 1  # acumula gradiente de N lotes antes de atualizar os pesos
    lr: float = 6e-4
    min_lr_ratio: float = 0.1  # a taxa de aprendizado termina em lr * min_lr_ratio
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 40
    log_every: int = 20
    patience: int = 5  # para depois de N avaliações sem melhora na validação (0 desliga)
    sample_tokens: int = 60  # tamanho da amostra impressa a cada avaliação (0 desliga)
    seed: int = 1337
    device: str = "auto"
    precision: str = "auto"  # auto | fp32 | bf16 | fp16
    compile: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        return cls(**_known_fields(cls, data))


# Tamanhos prontos. "model" vai para ModelConfig e "train" para TrainConfig.
# O lote efetivo é batch_size * grad_accum sequências de block_size tokens.
PRESETS: Dict[str, Dict[str, Dict[str, Any]]] = {
    # ~1 milhão de parâmetros: para testar o caminho todo em um ou dois minutos.
    "nano": {
        "model": dict(n_layer=4, n_head=4, n_embd=128, block_size=128),
        "train": dict(batch_size=32, grad_accum=1, lr=1e-3, max_steps=2000, warmup_steps=100),
    },
    # ~12 milhões: o padrão. Roda bem em qualquer Mac com Apple Silicon.
    "small": {
        "model": dict(n_layer=6, n_head=6, n_embd=384, block_size=256),
        "train": dict(batch_size=32, grad_accum=1, lr=6e-4, max_steps=5000, warmup_steps=200),
    },
    # ~30 milhões: precisa de mais texto (dezenas de MB) e de mais memória.
    "base": {
        "model": dict(n_layer=8, n_head=8, n_embd=512, block_size=512),
        "train": dict(batch_size=16, grad_accum=2, lr=4e-4, max_steps=10000, warmup_steps=400),
    },
    # ~90 milhões (porte do GPT-2 pequeno): só vale com centenas de MB de texto.
    "large": {
        "model": dict(n_layer=12, n_head=12, n_embd=768, block_size=1024),
        "train": dict(batch_size=4, grad_accum=8, lr=3e-4, max_steps=30000, warmup_steps=1000),
    },
}


def estimate_training_memory_gb(
    config: ModelConfig, batch_size: int, n_params: int, device_type: str = "cpu"
) -> float:
    """Estimativa da memória de um passo de treino, em GB (32 bits por número).

    A maior parte não são os pesos: são os valores intermediários de cada camada,
    guardados para o cálculo do gradiente, e eles crescem com o tamanho do lote.
    Os coeficientes foram ajustados a medições em CPU, em 25 formatos de modelo,
    e erram para cima, entre 1% e 8%.

    Na GPU da Apple entra uma parcela a mais. Em CPU e em NVIDIA a atenção roda em
    blocos e nunca monta a matriz inteira; no MPS a matriz de atenção (contexto x
    contexto, por cabeça) existe de fato e fica guardada em cada camada até o
    gradiente passar. Essa parcela não foi medida em um Mac: vem da conta do que
    o PyTorch guarda, e pesa nos contextos longos.
    """
    per_token = config.n_layer * (32 * config.n_embd + 5.2 * int(config.mlp_hidden))
    per_token += 4.4 * config.vocab_size + 7 * config.n_embd  # logits, embedding e norma final
    if device_type == "mps":
        per_token += (config.n_layer + 2) * config.n_head * config.block_size
    activations = batch_size * config.block_size * per_token
    weights = 3 * n_params  # os pesos e os dois estados do AdamW
    return 0.75 + 4 * (activations + weights) / 1e9


def fit_batch_to_memory(
    config: ModelConfig,
    batch_size: int,
    grad_accum: int,
    n_params: int,
    budget_gb: float,
    device_type: str = "cpu",
) -> Tuple[int, int]:
    """Reduz o lote até caber em ``budget_gb``, compensando com acúmulo de gradiente.

    O total de sequências por passo (lote x acúmulos) não diminui, então o treino
    aprende igual; só troca um pouco de velocidade por menos memória. Se nem o
    lote de 1 sequência couber, devolve o lote 1 mesmo assim.
    """
    while batch_size > 1:
        if estimate_training_memory_gb(config, batch_size, n_params, device_type) <= budget_gb:
            break
        batch_size, grad_accum = halve_batch(batch_size, grad_accum)
    return batch_size, grad_accum


def halve_batch(batch_size: int, grad_accum: int) -> Tuple[int, int]:
    """Metade do lote, com acúmulos suficientes para o passo ver as mesmas sequências."""
    smaller = max(1, batch_size // 2)
    total = batch_size * grad_accum
    return smaller, -(-total // smaller)  # divisão arredondada para cima


def auto_dropout(train_tokens: int) -> float:
    """Escolhe o dropout pelo tamanho do corpus: quanto menos texto, mais regularização."""
    if train_tokens < 5_000_000:
        return 0.2
    if train_tokens < 50_000_000:
        return 0.1
    return 0.0


def auto_vocab_size(corpus_bytes: int) -> int:
    """Escolhe o tamanho do vocabulário pelo tamanho do corpus.

    Com pouco texto, um vocabulário grande deixa cada token raro demais para o
    modelo aprender o que ele significa.
    """
    mb = corpus_bytes / 1e6
    if mb < 0.5:
        return 512
    if mb < 2:
        return 1024
    if mb < 8:
        return 2048
    if mb < 40:
        return 4096
    if mb < 200:
        return 8192
    return 16384


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _known_fields(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    """Ignora chaves desconhecidas, para que checkpoints antigos continuem abrindo."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}
