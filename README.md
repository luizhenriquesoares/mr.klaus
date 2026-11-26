# mr.klaus

Uma LLM escrita do zero em PyTorch: o tokenizer, o transformer, o treino e a
geração de texto estão todos aqui, em arquivos pequenos e comentados em português.
Você escolhe o material (PDFs, livros, anotações), treina no seu Mac e conversa
com o resultado.

```bash
mrklaus prepare    # lê seus PDFs e textos e monta o dataset
mrklaus train      # treina o modelo
mrklaus generate --prompt "Era uma vez"
```

Sem material próprio, o `mrklaus fetch` baixa uma parte de um conjunto de dados
público do Hugging Face, já convertida em texto de treino.

## O que esperar

A mr.klaus aprende **só com o texto que você der**. Ela começa sem saber nada, nem
português. Depois de treinar, ela escreve no estilo e com o vocabulário do seu
material: treinada em Machado de Assis, escreve parecido com Machado.

Ela não é um ChatGPT. Os modelos de conversa que você conhece têm centenas de vezes
mais parâmetros e foram treinados com uma fração enorme da internet. Com alguns
megabytes de texto e um notebook, o resultado é um modelo que continua textos de
forma plausível, não um que responde perguntas sobre o mundo. Quanto mais texto,
melhor ele escreve.

## Instalação no Mac

Precisa de Python 3.10 ou mais novo (`python3 --version`). O projeto foi testado no 3.12, em
um Mac, e no 3.13, em Linux.

```bash
git clone https://github.com/luizhenriquesoares/mr.klaus.git && cd mr.klaus \
  && python3 -m venv .venv && source .venv/bin/activate \
  && pip install --upgrade pip && pip install -e .
```

É um comando só, dividido em três linhas: se um passo falha, os seguintes não
rodam. O `pip` é atualizado antes porque o que vem com o Python do macOS é antigo
demais para instalar o projeto. Nas próximas vezes, basta entrar na pasta e
ativar o ambiente: `cd mr.klaus && source .venv/bin/activate`.

Confira se o PyTorch enxerga a GPU do Mac (tem que imprimir `True` em Apple Silicon):

```bash
python -c "import torch; print(torch.backends.mps.is_available())"
```

A mr.klaus usa a GPU da Apple (MPS) sozinha quando ela existe. Em outros
computadores usa GPU NVIDIA (CUDA) ou, na falta, a CPU.

## Passo a passo

### 1. Junte o material

Coloque seus arquivos na pasta `dados/` (pode ter subpastas), ou aponte para onde
eles já estão. São aceitos **PDF**, `.txt`, `.md`, `.epub` e `.html`, além dos
arquivos `.jsonl` e `.json` de conjuntos de dados (veja
[Treinando com um conjunto de dados do Hugging Face](#treinando-com-um-conjunto-de-dados-do-hugging-face)).

Para um primeiro teste, sem material próprio, dá para usar um livro em domínio
público, como Dom Casmurro no Projeto Gutenberg:

```bash
curl -L -o dados/dom_casmurro.txt https://www.gutenberg.org/ebooks/55752.txt.utf-8
```

### 2. Prepare o dataset

```bash
mrklaus prepare                              # usa a pasta dados/
mrklaus prepare --input ~/Documents/meus_pdfs    # ou outra pasta, ou arquivos soltos
```

Este passo extrai o texto dos PDFs, treina o tokenizer no seu material (o
vocabulário é escolhido pelo tamanho do corpus) e grava tudo em `processado/`,
separando 5% do texto para validação.

### 3. Descubra o que o seu Mac aguenta

```bash
mrklaus bench
```

Roda alguns passos de cada tamanho de modelo e mostra velocidade, memória e
quanto tempo um treino completo levaria. Leva um ou dois minutos.

### 4. Treine

```bash
mrklaus train                    # preset small, o padrão
mrklaus train --preset nano      # teste rápido, de minutos
```

O treino imprime a loss a cada 20 passos e, a cada 250, avalia o modelo e mostra
uma amostra de texto para você ver a evolução:

```
passo    500/5000 | loss  3.412 | lr 5.90e-04 | grad  0.61 | 21,40k tok/s | falta 12m30s
── avaliação no passo 500: treino 3.310 | validação 3.402 (perplexidade 30.0) | melhor até agora, salvo em best.pt
   amostra: ...
```

- As primeiras amostras têm palavras inventadas e frases sem sentido, às vezes
  com o símbolo `�` (bytes que não chegam a formar uma letra). É o esperado:
  elas melhoram conforme a loss cai.
- **Ctrl+C** interrompe e salva. `mrklaus train --resume` continua de onde parou.
- **O Mac fica acordado.** Um Mac parado dorme mesmo com um treino rodando, e
  dormindo o treino congela. Por isso o `train` pede ao macOS que não durma por
  inatividade enquanto ele roda (com o `caffeinate`, que já vem no sistema) e avisa
  no começo. A tela pode apagar; o treino segue. Fechar a tampa ainda faz o Mac
  dormir: o treino espera e continua quando você abrir. Em treinos longos, deixe o
  Mac na tomada. `--allow-sleep` desliga esse pedido.
- `checkpoints/mrklaus/best.pt` guarda o melhor ponto do treino; `last.pt`, o mais recente.
- Se a validação para de melhorar por 5 avaliações seguidas, o treino para sozinho:
  é sinal de que o modelo começou a decorar o texto em vez de aprender com ele.

### 5. Gere texto

```bash
mrklaus generate --prompt "Era uma vez"
mrklaus generate                             # sem prompt, ela começa um parágrafo sozinha
mrklaus generate --interactive               # você escreve o começo, ela continua
mrklaus generate --prompt "Capítulo 1" --max-tokens 500 --temperature 0.7 --seed 42
```

O modelo continua melhor um começo que se pareça com o material do treino: use
palavras e nomes que aparecem nos seus textos. Para um modelo treinado com
perguntas e respostas, use `--qa` (veja a seção sobre o Hugging Face).

| Opção | O que faz | Padrão |
| --- | --- | --- |
| `--temperature` | Ousadia. Perto de 0 fica previsível; acima de 1, criativo e mais propenso a errar. | 0.8 |
| `--top-k` | Considera só os k tokens mais prováveis. | 50 |
| `--top-p` | Considera o menor grupo de tokens que soma essa probabilidade. | 0.95 |
| `--min-p` | Descarta tokens muito menos prováveis que o favorito. | 0 (desligado) |
| `--repetition-penalty` | Acima de 1 desestimula repetir o que acabou de escrever. | 1.1 |
| `--seed` | Fixe um número para obter sempre o mesmo texto. | aleatório |

`mrklaus info` mostra os dados de um checkpoint (tamanho, passo, loss).

## Treinando com PDFs

Um PDF guarda a posição das letras na folha, não o texto. Por isso o `prepare`
faz uma limpeza ao extrair:

- remove número de página e cabeçalho ou rodapé que se repetem em toda folha;
- junta as linhas da folha de volta em parágrafos;
- emenda palavras divididas no fim da linha (`exem-` + `plo` vira `exemplo`),
  preservando os hífens de verdade (`levantou-se`, `guarda-chuva`).

O texto que saiu de cada PDF fica em `processado/texto_extraido/`. **Vale abrir e
conferir**: é exatamente isso que o modelo vai ler. Tabelas, fórmulas e páginas
em várias colunas costumam sair embaralhadas; se for o caso, edite o `.txt`,
coloque-o em `dados/` no lugar do PDF e prepare de novo. Para usar o texto do PDF
como sai, sem a limpeza, use `--pdf-raw`.

**PDF escaneado** (foto ou digitalização das páginas) não tem texto dentro, só
imagem. O `prepare` avisa e pula esses arquivos. Para aproveitá-los, passe antes
por OCR, por exemplo com o [OCRmyPDF](https://ocrmypdf.readthedocs.io):

```bash
brew install ocrmypdf tesseract-lang
ocrmypdf -l por --skip-text escaneado.pdf com_texto.pdf
```

## Treinando com um conjunto de dados do Hugging Face

O [Hugging Face](https://huggingface.co/datasets) reúne conjuntos de dados
públicos, muitos deles com perguntas e respostas sobre um assunto. Eles chegam a
dezenas de gigabytes, muito mais do que um modelo deste tamanho aproveita. O
`mrklaus fetch` baixa só uma parte e já grava o texto pronto para o treino:

```bash
mrklaus fetch https://huggingface.co/datasets/dono/conjunto --out conjuntos/nome
mrklaus prepare --input conjuntos/nome --out processado/nome
mrklaus train --data processado/nome --out checkpoints/nome
mrklaus generate --ckpt checkpoints/nome/best.pt --qa --prompt "Uma pergunta"
```

O que foi baixado fica em `conjuntos/`, separado dos seus textos em `dados/`: o
`mrklaus prepare` sem opções continua lendo só o seu material, e o modelo do
conjunto fica em pastas próprias. Para treinar um modelo com os dois juntos:
`mrklaus prepare --input dados conjuntos/nome`.

O que o `fetch` faz:

- Junta **30 MB de texto** por padrão, a medida do preset `small`. `--max-mb 100`
  pede mais; para isso vale treinar com `--preset base`.
- Lê os arquivos `.json` e `.jsonl` do conjunto e reconhece os formatos comuns:
  conversas (`conversations`, `messages`), pares de pergunta e resposta
  (`instruction`/`output`, `question`/`answer`, `prompt`/`response`,
  `user`/`assistant`) e texto corrido (`text`, `content`). Cada registro vira um
  documento no formato `Pergunta: ... Resposta: ...`. As instruções de sistema,
  repetidas em todo registro, ficam de fora.
- Um registro feito só de campos curtos (um incidente, o ano e a categoria, ou um
  sistema e uma lista de passos) vira uma ficha, com uma linha `campo: valor`
  para cada campo. Linhas de tabela, só com siglas e números, não entram.
- Arquivos de outros formatos (`.txt`, `.csv`, `.parquet`, compactados) não são
  lidos. O `fetch` diz quantos o conjunto tem e de que tipos.
- Baixa uma vez só os arquivos que aparecem copiados em várias pastas e pula os
  registros repetidos.
- Traz os arquivos pequenos inteiros e divide o resto do espaço por igual entre
  os grandes. De um arquivo grande com um registro por linha saem trechos
  espalhados do começo ao fim, não só o começo.
- **Continua de onde parou**: se a internet cair ou você apertar Ctrl+C, rode o
  mesmo comando de novo. Pedir um `--max-mb` maior completa o que já foi baixado.
- `--list` mostra as pastas do conjunto sem baixar nada; `--include pasta1 pasta2`
  e `--exclude` escolhem o que entra (aceitam `*`).

**Conjuntos que pedem login.** Alguns conjuntos só liberam os arquivos para quem
tem conta e aceitou as condições do autor. Nesse caso:

1. crie uma conta em <https://huggingface.co/join>;
2. abra a página do conjunto, logado, e aceite as condições (o autor passa a ver
   o nome de usuário e o e-mail da sua conta);
3. crie um token do tipo **Read** em <https://huggingface.co/settings/tokens>.

O `fetch` pede o token quando precisa e não mostra o que você cola. Com a sua
confirmação, ele fica guardado em `~/.cache/huggingface/token`, legível só pela
sua conta do computador, para não pedir de novo. O token é uma senha: não o
escreva na linha de comando nem o mande para ninguém. Se ele vazar, apague-o na
mesma página em que foi criado.

Se o token vale mas a conta ainda não tem acesso ao conjunto, o `fetch` explica
o que falta e espera: aceite as condições na página e aperte Enter, ou cole o
token de outra conta. Não é preciso rodar o comando de novo.

**Perguntas e respostas.** Com `--qa`, o `generate` trata o prompt como uma
pergunta, escreve do jeito que o modelo viu no treino e para no fim da resposta.
Faça a pergunta no idioma do conjunto. Para conversar, sem digitar o comando a
cada pergunta:

```bash
mrklaus generate --ckpt checkpoints/nome/best.pt --qa --interactive
```

```
você> What is phishing?
klaus> ...
```

Cada pergunta é respondida sozinha: o modelo não lembra das anteriores. Uma
linha vazia encerra.

O aviso do começo continua valendo: treinado do zero com 30 MB, o modelo aprende
o vocabulário e o jeito das respostas do conjunto, e escreve textos que parecem
uma resposta. Ele não confere fatos, e o que escreve não serve como orientação
técnica.

Arquivos `.jsonl` ou `.json` que você baixou por conta própria também podem ir
direto para `dados/`: o `prepare` lê os mesmos formatos.

## Tamanhos de modelo

| Preset | Parâmetros | Contexto | Texto recomendado | Memória no treino |
| --- | --- | --- | --- | --- |
| `nano` | 1,3 milhão | 128 tokens | até 1 MB (um livro curto) | 1,4 GB |
| `small` (padrão) | 12 milhões | 256 tokens | 1 a 30 MB | 5,0 GB |
| `base` | 27 milhões | 512 tokens | 30 MB ou mais | 7,6 GB |
| `large` | 88 milhões | 1024 tokens | centenas de MB | 8,8 GB |

A memória foi medida em CPU, com o lote padrão de cada preset e vocabulário de
4096 tokens. Na GPU do Mac os contextos longos custam mais, porque lá a matriz
de atenção fica inteira na memória: a estimativa é de 1,5, 5,4, 9,3 e 11,9 GB,
e ela ainda não foi conferida em um Mac. O `mrklaus bench` mostra o valor real
no seu aparelho.

**Medido em um MacBook Air** com Apple Silicon e 16 GB de memória (Python 3.12,
PyTorch 2.15): o `small`, com lotes de 32 sequências de 256 tokens, treina na GPU
a cerca de 12,6 mil tokens por segundo, o que põe os 5000 passos do padrão perto
de uma hora. O `fetch` do conjunto usado nesse teste levou 1m49s para baixar
41 MB e juntar 30 MB de texto.

Você não precisa fazer conta: **o treino escolhe o lote pela memória do
aparelho**, usando até 35% dela. Em um Mac de 8 GB, por exemplo, o `small` roda
com lotes de 8 sequências e acumula 4 deles por passo, o que dá o mesmo
aprendizado com menos memória e um pouco menos de velocidade. Se ainda assim
faltar memória no meio do treino, o lote cai pela metade e o treino continua.

Regras de bolso:

- Um modelo grande com pouco texto decora o texto. Prefira o preset menor quando
  estiver em dúvida, e junte mais material antes de subir de tamanho.
- 1 MB de texto dá mais ou menos 300 mil tokens. Um romance tem de 0,3 a 1 MB.
- Qualquer valor do preset pode ser trocado: `--n-layer`, `--n-embd`,
  `--block-size`, `--batch-size`, `--lr`, `--max-steps`... Veja `mrklaus train --help`.

## Continuar o treino com textos novos

Para ensinar material novo a um modelo já treinado, prepare os textos com o
tokenizer dele e comece dos pesos dele:

```bash
mrklaus prepare --input novos_textos/ --out processado_novo --tokenizer checkpoints/mrklaus/best.pt
mrklaus train --data processado_novo --out checkpoints/mrklaus_v2 --init-from checkpoints/mrklaus/best.pt --lr 1e-4
```

## As técnicas por dentro

| Onde | O que tem |
| --- | --- |
| `mrklaus/tokenizer.py` | BPE em nível de byte treinado do zero, com pré-tokenização por regex, treino incremental (não reconta o corpus a cada fusão), normalização Unicode e tokens especiais. |
| `mrklaus/readers.py` | Leitura de PDF, EPUB, HTML e texto puro, com detecção de UTF-8 e Latin-1 e a limpeza de PDF descrita acima. |
| `mrklaus/records.py` | Leitura de conjuntos de dados em JSON e JSONL sem carregar o arquivo inteiro, tolerante a arquivos cortados ou com trechos inválidos, e conversão dos formatos de conversa em texto. |
| `mrklaus/hub.py` | Download parcial de conjuntos do Hugging Face só com a biblioteca padrão: lista em páginas, cópias repetidas, trechos espalhados de arquivos grandes, retomada, login com token. |
| `mrklaus/data.py` | Dataset em arquivo mapeado em memória, validação tirada de trechos espalhados pelo corpus, lotes de janelas aleatórias, ponto de partida da geração escolhido pelos dados. |
| `mrklaus/model.py` | Transformer decodificador com RoPE (posição rotacional), RMSNorm com pré-normalização, MLP SwiGLU, atenção com GQA (grouped-query attention), QK-norm, flash attention, cache KV para geração rápida, pesos compartilhados entre entrada e saída e inicialização escalada pela profundidade. |
| `mrklaus/train.py` | AdamW com decaimento só nas matrizes, aquecimento linear e decaimento em cosseno, acúmulo e corte de gradiente, precisão mista, avaliação em trechos fixos, melhor checkpoint, parada antecipada, retomada, lote reduzido sozinho quando falta memória. |
| `mrklaus/generate.py` | Amostragem com temperatura, top-k, top-p, min-p e penalidade de repetição, com saída palavra a palavra. |
| `mrklaus/config.py` | Presets e as escolhas automáticas: vocabulário e dropout pelo tamanho do corpus, lote pela memória do aparelho. |

Cada arquivo começa explicando o que faz e por quê. É um bom jeito de aprender
como uma LLM funciona: leia na ordem `tokenizer` → `model` → `train` → `generate`.

## Quando algo dá errado

- **`zsh: killed` ao criar o ambiente**: o macOS encerrou o `python3` padrão antes
  de ele terminar. Se houver outro Python instalado, crie o ambiente com ele e
  siga com a instalação: `python3.12 -m venv --clear .venv` (troque pelo número da
  versão que você tem; `ls /opt/homebrew/bin | grep python3` mostra as do Homebrew).
- **O Mac ficou lento demais**: quando a memória aperta, o macOS passa a usar o
  disco como memória e tudo arrasta, antes de dar erro. Diminua o lote e compense
  com acúmulo (`--batch-size 4 --grad-accum 8`), reduza o contexto
  (`--block-size 128`) ou use um preset menor.
- **O treino levou muito mais que o previsto**: o Mac dormiu no meio, por causa da
  tampa fechada ou de `--allow-sleep`. Dormindo, o treino congela; ele continua
  sozinho quando o Mac acorda, do ponto em que estava.
- **Faltou memória**: o treino já corta o lote pela metade sozinho e segue. Se o
  erro aparecer mesmo com lote de 1 sequência, o modelo não cabe no aparelho:
  feche outros programas, reduza o contexto ou use um preset menor.
- **A loss virou NaN**: a taxa de aprendizado está alta. Tente `--lr 3e-4`.
- **A validação piora enquanto a loss de treino cai**: o modelo está decorando.
  Use mais texto, um preset menor ou `--dropout 0.3`. O `best.pt` já guarda o
  ponto antes de piorar.
- **O texto gerado repete muito**: aumente `--repetition-penalty` (1.2 ou 1.3) ou
  a `--temperature`.
- **O `fetch` parou no meio**: rode o mesmo comando de novo. Ele guarda o que já
  baixou e continua dali.
- **O `fetch` diz que o Hugging Face não liberou o conjunto**: o token vale, mas
  a conta ainda não aceitou as condições na página do conjunto (ou o autor ainda
  não aprovou o pedido), ou o token é do tipo "Fine-grained" sem a permissão de
  ler conjuntos com condições de acesso. Um token do tipo "Read" resolve.
- **Erro estranho na GPU do Mac**: rode com `--device cpu` para comparar. Em
  modelos pequenos como o `nano` a CPU às vezes é até mais rápida; o
  `mrklaus bench --device cpu` mostra a diferença.
- **Precisão mista no Mac**: o padrão ali é 32 bits. `--precision bf16` pode
  acelerar em versões recentes do PyTorch; se não funcionar, o treino avisa e
  volta sozinho para 32 bits.

## Estrutura

```
mr.klaus/
├── mrklaus/          o código (um arquivo por peça)
├── tests/            testes automáticos
├── dados/            seus PDFs e textos (fora do git)
├── conjuntos/        o que o fetch baixa do Hugging Face (fora do git)
├── processado/       dataset gerado pelo prepare (fora do git)
└── checkpoints/      modelos treinados (fora do git)
```

## Testes

```bash
python -m pip install -e ".[dev]" && python -m pytest
```

Com `python -m`, o pytest usado é sempre o do ambiente `.venv`, mesmo que exista
outro instalado no computador.

Os testes rodam em segundos na CPU e conferem, entre outras coisas, que o
tokenizer incremental dá o mesmo resultado que um BPE de referência, que o cache
KV produz exatamente os mesmos números que a passada completa, que o modelo não
enxerga tokens futuros e que um PDF diagramado volta a ser o texto original. O
`fetch` é testado contra um Hugging Face de mentira que roda na própria máquina
(`tests/fake_hub.py`): nenhum teste usa a internet.

O projeto foi escrito em Linux, na CPU, e conferido em um MacBook Air com Apple
Silicon: lá os testes passam todos, com os da GPU, em cerca de 35 segundos.
`tests/test_gpu.py` roda sozinho quando há GPU (MPS ou CUDA) e confere que ela
chega aos mesmos números da CPU, que o treino completo funciona nela e que o
cache KV continua exato. Sem GPU esses testes são pulados, e fora do Mac também
o que confere o pedido para o macOS não dormir. Vale rodar os testes uma vez
depois de instalar.
