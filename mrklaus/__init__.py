"""mr.klaus: uma LLM escrita do zero em PyTorch.

O pacote é dividido em peças pequenas, uma por arquivo:

- ``tokenizer``: BPE em nível de byte, treinado no seu próprio texto.
- ``readers``: leitura de .txt, .md, .html, .epub e .pdf.
- ``records``: leitura de conjuntos de dados em .json e .jsonl (perguntas e respostas).
- ``hub``: baixa uma parte de um conjunto de dados do Hugging Face.
- ``data``: transforma os textos em tokens e monta os lotes de treino.
- ``model``: o transformer (RoPE, RMSNorm, SwiGLU, GQA, QK-norm, cache KV).
- ``train``: laço de treino (AdamW, aquecimento + cosseno, precisão mista...).
- ``generate``: amostragem (temperatura, top-k, top-p, min-p, repetição).
- ``cli``: os comandos ``mrklaus fetch | prepare | train | generate | info | bench``.
"""

import os as _os

# Se alguma operação ainda não existir na GPU da Apple (MPS), o PyTorch roda só
# ela na CPU em vez de parar com erro. Precisa ser definido antes de importar torch.
_os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "0.1.3"
