"""O transformer do mr.klaus: um decodificador no estilo das LLMs atuais.

Técnicas usadas, na ordem em que aparecem no arquivo:

- **RMSNorm** no lugar da LayerNorm: mais simples e tão boa quanto.
- **RoPE** (posição rotacional): a posição entra girando consultas e chaves,
  então a atenção enxerga distâncias relativas e não precisa de embedding de posição.
- **Atenção com GQA** (grouped-query attention): várias cabeças de consulta podem
  dividir a mesma cabeça de chave/valor, economizando parâmetros e memória.
- **QK-norm**: consultas e chaves normalizadas antes do produto, o que evita
  atenção saturada e deixa o treino estável com taxas de aprendizado maiores.
- **Flash attention** via ``F.scaled_dot_product_attention``.
- **Cache KV**: na geração, chaves e valores já calculados são guardados, e cada
  token novo custa uma passada só sobre ele, não sobre o texto inteiro.
- **SwiGLU** no lugar do MLP com GELU.
- **Pré-normalização** e conexões residuais, com a saída de cada bloco iniciada
  pequena para o sinal não explodir em redes fundas.
- **Pesos compartilhados** entre o embedding de entrada e a camada de saída.
"""

from __future__ import annotations

import inspect
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    """Divide o vetor pela raiz da média dos quadrados e aplica um ganho aprendido."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A conta é feita em float32 mesmo com precisão mista, por estabilidade.
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


def build_rope_cache(seq_len: int, head_dim: int, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tabelas de cosseno e seno do RoPE, de formato (seq_len, head_dim / 2).

    Cada par de dimensões gira com uma frequência diferente: as primeiras giram
    rápido (distinguem vizinhos), as últimas devagar (distinguem posições distantes).
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Gira ``x`` (lote, cabeças, tempo, head_dim) pelo ângulo da posição de cada token.

    A dimensão i faz par com a dimensão i + head_dim/2. Tudo com números reais,
    sem tensores complexos, que nem toda GPU suporta.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class KVCache:
    """Chaves e valores já calculados de cada camada, usados só na geração."""

    def __init__(self, n_layer: int) -> None:
        self.keys: List[Optional[torch.Tensor]] = [None] * n_layer
        self.values: List[Optional[torch.Tensor]] = [None] * n_layer
        self.length = 0  # quantos tokens já estão no cache


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = int(config.n_kv_head)
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.qk_norm = config.qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[KVCache] = None,
        layer: int = 0,
    ) -> torch.Tensor:
        batch, time, _ = x.shape
        q = self.q_proj(x).view(batch, time, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, time, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, time, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            if cache.keys[layer] is not None:
                k = torch.cat((cache.keys[layer], k), dim=2)
                v = torch.cat((cache.values[layer], v), dim=2)
            cache.keys[layer], cache.values[layer] = k, v

        if self.n_kv_head != self.n_head:
            repeat = self.n_head // self.n_kv_head
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        # Máscara causal: cada posição só enxerga a si mesma e as anteriores.
        total = k.shape[2]
        mask = None
        is_causal = False
        if time == total:
            is_causal = time > 1
        elif time > 1:
            # Vários tokens novos entrando sobre um cache que já tem conteúdo.
            # Montada na CPU e depois enviada: nem toda GPU faz tril() em booleanos.
            mask = torch.ones(time, total, dtype=torch.bool).tril(diagonal=total - time).to(x.device)
        # Sem dropout dentro da atenção: a máscara teria o tamanho da matriz de atenção
        # inteira (muita memória) e o dropout dos blocos já regulariza o bastante.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(batch, time, self.n_head * self.head_dim)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    """MLP com porta: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int(config.mlp_hidden)
        # Uma única camada calcula "gate" e "up" juntos; o resultado é dividido ao meio.
        self.fc = nn.Linear(config.n_embd, 2 * hidden, bias=False)
        self.proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.fc(x).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * up)


class Block(nn.Module):
    """Um bloco do transformer: atenção e MLP, cada um com norma antes e soma residual."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(config.n_embd, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = SwiGLU(config)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x, cos, sin, cache: Optional[KVCache] = None, layer: int = 0):
        x = x + self.drop(self.attn(self.norm_1(x), cos, sin, cache, layer))
        x = x + self.drop(self.mlp(self.norm_2(x)))
        return x


class MrKlaus(nn.Module):
    """O modelo completo: recebe ids de token e devolve a pontuação de cada próximo token."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.norm_f = RMSNorm(config.n_embd, config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(config.block_size, config.head_dim, config.rope_base)
        # persistent=False: as tabelas são recalculadas ao carregar, não vão para o checkpoint.
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # As camadas que escrevem no fluxo residual começam menores, proporcional à
        # profundidade, para a soma de muitos blocos não explodir no início do treino.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def new_cache(self) -> KVCache:
        return KVCache(self.config.n_layer)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[KVCache] = None,
        last_only: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """``idx`` e ``targets`` têm formato (lote, tempo).

        Devolve ``(logits, loss)``. ``loss`` só existe quando ``targets`` é passado.
        Com ``last_only=True`` calcula os logits só da última posição (geração).
        """
        _, time = idx.shape
        start = cache.length if cache is not None else 0
        if start + time > self.config.block_size:
            raise ValueError(
                f"Sequência de {start + time} tokens não cabe no contexto de {self.config.block_size}."
            )
        cos = self.rope_cos[start : start + time]
        sin = self.rope_sin[start : start + time]

        x = self.drop(self.tok_emb(idx))
        for layer, block in enumerate(self.blocks):
            x = block(x, cos, sin, cache, layer)
        if cache is not None:
            cache.length += time
        x = self.norm_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss
        if last_only:
            x = x[:, -1:, :]
        return self.lm_head(x), None

    @torch.no_grad()
    def next_token_logits(self, ids: Sequence[int], cache: Optional[KVCache] = None) -> torch.Tensor:
        """Passa ``ids`` pelo modelo e devolve os logits do próximo token, na CPU."""
        device = self.tok_emb.weight.device
        idx = torch.tensor([list(ids)], dtype=torch.long, device=device)
        logits, _ = self(idx, cache=cache, last_only=True)
        return logits[0, -1].float().cpu()

    def configure_optimizer(
        self, lr: float, weight_decay: float, betas: Tuple[float, float], device_type: str
    ) -> torch.optim.Optimizer:
        """AdamW com decaimento de peso só nas matrizes.

        Ganhos de normalização (vetores) não levam decaimento: puxá-los para zero
        só atrapalha.
        """
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        extra = {}
        if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
            extra["fused"] = True
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, **extra)
