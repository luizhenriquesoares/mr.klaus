# mr.klaus

LLM escrita do zero em PyTorch, treinada com os textos do dono do repositório.
O README explica o uso; este arquivo guarda as regras para quem mexe no código.

## Commits

- Nunca coloque o Claude como autor ou coautor de um commit. Nada de
  `Co-Authored-By: Claude`, de link de sessão do Claude nem de qualquer outra
  linha de atribuição a IA na mensagem.
- O autor e o committer são sempre o dono do repositório (luizhenriquesoares).
- `.claude/settings.json` já desliga essas linhas no Claude Code; não reative.

## Convenções

- Documentação, comentários, mensagens de terminal e textos de ajuda em
  português do Brasil. Nomes de variáveis, funções e opções em inglês.
- Compatível com Python 3.9 ou mais novo: use `from __future__ import annotations`
  e `Optional[...]` em vez de `X | None` onde o tipo for avaliado em tempo de execução.
- Dependências: só `torch`, `numpy` e `pypdf`. Pense duas vezes antes de somar outra.
  O `mrklaus fetch` fala com o Hugging Face só com a biblioteca padrão (`hub.py`).
- O token do Hugging Face é uma senha: nunca em argumento de linha de comando, em
  mensagem de erro, em arquivo do projeto ou em teste. O `fetch` o pede com `getpass`.
- O alvo principal é Mac com Apple Silicon (MPS). Evite `float64`, tensores
  complexos e operações que só existem em CUDA. A amostragem roda na CPU de propósito.

## Antes de entregar uma mudança

```bash
python -m pip install -e ".[dev]" && python -m pytest
```

Os testes rodam em poucos segundos na CPU. Toda técnica nova entra com teste:
o cache KV, por exemplo, é comparado com a passada completa em `tests/test_model.py`.

Nenhum teste usa a internet: `tests/fake_hub.py` sobe um Hugging Face de mentira
na própria máquina (login, páginas, redirecionamento, quedas de conexão). Mudou o
`hub.py`? Acrescente ali o comportamento do servidor que a mudança precisa.

`tests/test_awake.py` troca o `caffeinate` do macOS por um de mentira, para rodar
em qualquer sistema; só o último teste usa o de verdade, e é pulado fora do Mac.

`tests/test_gpu.py` repete as conferências principais na GPU (MPS ou CUDA) e é
pulado em máquina sem GPU. `MRKLAUS_TEST_DEVICE=cpu python -m pytest tests/test_gpu.py`
roda esses mesmos testes na CPU, para conferir os próprios testes.
