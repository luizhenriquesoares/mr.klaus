"""Baixa uma parte de um conjunto de dados do Hugging Face, já como texto de treino.

Os conjuntos de dados públicos chegam a dezenas de gigabytes, muito mais do que
um modelo pequeno aproveita. ``fetch_dataset`` lista os arquivos ``.json`` e
``.jsonl`` do conjunto, baixa só o que precisa de cada um e grava o texto dos
registros em ``conjuntos/``, até juntar a quantidade pedida:

- cópias do mesmo arquivo em pastas diferentes são baixadas uma vez só;
- os arquivos pequenos entram inteiros e o resto do espaço é dividido por igual
  entre os grandes;
- de um arquivo grande em linhas (JSONL) saem trechos espalhados do começo ao
  fim, não só o começo, para a amostra representar o arquivo todo;
- rodar de novo continua de onde parou, e pedir mais megabytes completa o que
  já foi baixado.

Tudo com a biblioteca padrão do Python. Conjuntos que pedem login usam um token
do Hugging Face, digitado sem aparecer na tela e nunca passado na linha de comando.
"""

from __future__ import annotations

import fnmatch
import getpass
import hashlib
import http.client
import importlib.util
import json
import os
import re
import shlex
import ssl
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Union
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

from . import __version__
from .records import JsonObjectScanner, describe_keys, iter_texts
from .utils import Progress

DEFAULT_ENDPOINT = "https://huggingface.co"
# Fora de dados/, de propósito: o "mrklaus prepare" sem opções continua lendo só os
# textos de quem usa, sem misturar com dezenas de megabytes de um conjunto baixado.
DEFAULT_FOLDER = "conjuntos"
MANIFEST = ".mrklaus-fetch.json"  # oculto: o prepare não lê arquivos que começam com ponto
DATA_EXTS = (".jsonl", ".ndjson", ".json")
LINE_EXTS = (".jsonl", ".ndjson")  # um registro por linha: dá para começar a ler do meio
MAX_FILES = 400  # mais arquivos que isto, só uma parte deles é usada
# Sobe quando o conversor passa a aproveitar registros que antes ficavam de fora (a versão 2
# trouxe as fichas). Os arquivos que não renderam nada com um conversor antigo são lidos de novo.
CONVERTER = 2

_CHUNK = 1 << 16
_ATTEMPTS = 3  # tentativas por pedido e por arquivo, quando a conexão falha
_MIN_SPAN_FILE = 16 << 20  # arquivos menores que isto são lidos só do começo
_SPAN_BYTES = 8 << 20  # um trecho a cada tantos bytes de arquivo...
_MAX_SPANS = 8  # ...até este número de trechos
_MIN_SPAN_TEXT = 64_000  # um trecho precisa render pelo menos isto de texto
_MIN_SOURCE = 4 << 20  # quanto ler de um trecho antes de desistir de achar texto novo...
_SOURCE_PER_TEXT = 16  # ...ou esta proporção do texto pedido, o que for maior
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


class HubError(ValueError):
    """Um problema ao falar com o Hugging Face, já explicado para quem está no terminal."""

    def __init__(self, message: str, status: int = 0, code: str = "") -> None:
        super().__init__(message)
        self.status = status  # código HTTP, quando veio de uma resposta do servidor
        self.code = code  # o cabeçalho X-Error-Code do Hugging Face ("GatedRepo", ...)


class NetworkError(HubError):
    """A conexão falhou ou caiu no meio de uma resposta."""


class _Unsegmented(Exception):
    """Este arquivo não pode ser lido em trechos: leia só do começo."""


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    oid: str  # identificador do conteúdo: cópias do mesmo arquivo têm o mesmo


# ----------------------------------------------------------------- endereço e token


def dataset_id(reference: str, endpoint: str = DEFAULT_ENDPOINT) -> str:
    """Aceita o endereço da página do conjunto ou o nome ``dono/conjunto``."""
    text = reference.strip()
    hosts = {"huggingface.co", "www.huggingface.co", "hf.co", urlsplit(endpoint).netloc.lower()}
    if "://" not in text and text.split("/", 1)[0].lower() in hosts:
        text = "https://" + text
    if "://" in text:
        parts = urlsplit(text)
        if parts.netloc.lower() not in hosts:
            raise HubError(f"Só sei baixar conjuntos de dados do Hugging Face (huggingface.co), não de {parts.netloc}.")
        segments = [unquote(part) for part in parts.path.split("/") if part]
        if not segments or segments[0] != "datasets":
            raise HubError(
                "Esse endereço não é de um conjunto de dados. O endereço de um conjunto começa com "
                "https://huggingface.co/datasets/ (o de um modelo pronto não tem o /datasets/, e a "
                "mr.klaus não baixa modelos: ela treina o próprio, do zero)."
            )
        segments = segments[1:]
    else:
        segments = [part for part in text.split("/") if part]
        if segments and segments[0] == "datasets":
            segments = segments[1:]
    # O que vier depois do nome (/tree/main, /viewer, ...) não faz parte dele.
    for index, part in enumerate(segments):
        if part in ("tree", "blob", "resolve", "viewer", "discussions", "commits", "raw") and index >= 2:
            segments = segments[:index]
            break
    name = "/".join(segments[:2])
    if not re.fullmatch(r"[\w.\-]+(/[\w.\-]+)?", name) or len(segments) > 2:
        raise HubError(
            f"Não entendi qual é o conjunto de dados em: {reference}\n"
            "Passe o endereço da página (https://huggingface.co/datasets/dono/conjunto) ou só dono/conjunto."
        )
    return name


def token_path() -> Path:
    """Onde o token fica guardado: o mesmo lugar usado pelas ferramentas do Hugging Face."""
    explicit = os.environ.get("HF_TOKEN_PATH")
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HF_HOME")
    if not home:
        home = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache"), "huggingface")
    return Path(home).expanduser() / "token"


def stored_token() -> Optional[str]:
    """O token já disponível neste computador: variável de ambiente ou arquivo guardado."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    try:
        value = token_path().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return value or None


def store_token(token: str) -> Path:
    """Guarda o token em um arquivo que só o dono da conta do computador consegue ler."""
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token)
    os.chmod(path, 0o600)  # se o arquivo já existia, as permissões antigas continuavam valendo
    return path


# ----------------------------------------------------------------------- servidor


class _Redirects(HTTPRedirectHandler):
    """Segue redirecionamentos sem levar o token para outro servidor.

    Os arquivos grandes do Hugging Face ficam em outro endereço: o pedido é
    redirecionado para lá com uma autorização temporária na própria URL. O token
    da conta não pode ir junto.
    """

    def __init__(self, may_send_token: Callable[[str], bool]) -> None:
        self._may_send_token = may_send_token

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D102
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and not self._may_send_token(newurl):
            new.headers = {key: value for key, value in new.headers.items() if key.lower() != "authorization"}
        return new


class Hub:
    """O pouco da API do Hugging Face de que a mr.klaus precisa, só com a biblioteca padrão."""

    def __init__(self, endpoint: Optional[str] = None, token: Optional[str] = None, timeout: float = 30.0) -> None:
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
        self.token = token
        self.timeout = timeout
        self.downloaded = 0  # bytes de arquivos recebidos
        self.requests = 0
        self._origin = urlsplit(self.endpoint)
        self._context: Optional[ssl.SSLContext] = None
        self._bundled_certificates = False
        self._opener = self._build_opener()

    # -- pedidos

    def _build_opener(self):  # noqa: ANN202
        handlers: List[Any] = [_Redirects(self._may_send_token)]
        if self._origin.scheme == "https":
            handlers.append(HTTPSHandler(context=self._context or ssl.create_default_context()))
        if self._origin.hostname in _LOOPBACK:
            handlers.append(ProxyHandler({}))  # um servidor nesta máquina não passa por proxy
        return build_opener(*handlers)

    def _may_send_token(self, url: str) -> bool:
        """O token só vai para o próprio Hugging Face, e só por conexão cifrada."""
        target = urlsplit(url)
        same = (target.scheme, target.netloc.lower()) == (self._origin.scheme, self._origin.netloc.lower())
        return same and (target.scheme == "https" or target.hostname in _LOOPBACK)

    def open(self, url: str, headers: Optional[Dict[str, str]] = None):  # noqa: ANN201
        """Faz um GET e devolve a resposta aberta. Repete sozinho quando a falha é passageira."""
        waited = False
        attempt = 0
        while True:
            attempt += 1
            request = Request(url, headers={"User-Agent": f"mrklaus/{__version__}", "Accept-Encoding": "identity"})
            for key, value in (headers or {}).items():
                request.add_header(key, value)
            if self.token and self._may_send_token(url):
                request.add_header("Authorization", "Bearer " + self.token)
            self.requests += 1
            try:
                return self._opener.open(request, timeout=self.timeout)
            except HTTPError as error:
                status = error.code
                pause = _retry_after(error.headers)
                if status == 429 and not waited and pause is not None and pause <= 330:
                    # O Hugging Face limita os pedidos por janela de tempo e diz quanto falta.
                    print(f"\nO Hugging Face pediu uma pausa de {int(pause) + 1}s; esperando...", file=sys.stderr)
                    error.close()
                    time.sleep(pause + 1)
                    waited = True
                    continue
                if status in (429, 500, 502, 503, 504) and attempt < _ATTEMPTS:
                    error.close()
                    time.sleep(2**attempt)
                    continue
                if status == 429:
                    error.close()
                    raise NetworkError(
                        "O Hugging Face está limitando os pedidos desta conexão.\n"
                        "Espere alguns minutos e rode o mesmo comando de novo: ele continua de onde parou.",
                        status,
                    ) from None
                raise _server_error(error, url) from None
            except (URLError, OSError, http.client.HTTPException) as error:
                reason = getattr(error, "reason", error)
                if isinstance(reason, ssl.SSLCertVerificationError) and not self._bundled_certificates:
                    # Python instalado sem a lista de certificados do sistema (acontece no
                    # macOS). A conferência continua valendo, com a lista que veio com o pip.
                    self._bundled_certificates = True
                    self._context = _bundled_certificates()
                    if self._context is not None:
                        self._opener = self._build_opener()
                        attempt -= 1
                        continue
                    raise NetworkError(
                        "O Python deste computador está sem os certificados para conferir a identidade do "
                        "Hugging Face.\nInstale-os com:  pip install certifi\nE rode o comando de novo."
                    ) from None
                if attempt < _ATTEMPTS:
                    time.sleep(2**attempt)
                    continue
                raise NetworkError(
                    f"Não consegui falar com {urlsplit(url).netloc}: {reason}\n"
                    "Confira a internet e rode o mesmo comando de novo: ele continua de onde parou."
                ) from None

    def get_json(self, url: str) -> Tuple[Any, Any]:
        """Devolve (conteúdo JSON, cabeçalhos da resposta)."""
        response = self.open(url)
        try:
            body = response.read()
        except (OSError, http.client.HTTPException) as error:
            raise NetworkError(f"A conexão caiu no meio da resposta: {error}") from None
        finally:
            response.close()
        try:
            return json.loads(body.decode("utf-8")), response.headers
        except ValueError:
            raise HubError(f"Resposta inesperada de {urlsplit(url).path} (não é JSON).") from None

    # -- o que a mr.klaus usa

    def whoami(self) -> str:
        """O nome da conta dona do token. Falha com 401 se o token não vale."""
        data, _ = self.get_json(f"{self.endpoint}/api/whoami-v2")
        return str(data.get("name") or "") if isinstance(data, dict) else ""

    def dataset_info(self, repo: str) -> Dict[str, Any]:
        data, _ = self.get_json(f"{self.endpoint}/api/datasets/{quote(repo)}")
        return data if isinstance(data, dict) else {}

    def list_files(self, repo: str, revision: str = "main") -> List[RemoteFile]:
        """Todos os arquivos do conjunto, com tamanho. A lista vem em páginas."""
        url = f"{self.endpoint}/api/datasets/{quote(repo)}/tree/{quote(revision, safe='')}?recursive=true"
        files: List[RemoteFile] = []
        for _ in range(10_000):
            page, headers = self.get_json(url)
            if not isinstance(page, list):
                raise HubError("Resposta inesperada do Hugging Face ao listar os arquivos.")
            for item in page:
                if not isinstance(item, dict) or item.get("type") != "file" or not item.get("path"):
                    continue
                lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
                files.append(
                    RemoteFile(
                        path=str(item["path"]),
                        size=int(lfs.get("size") or item.get("size") or 0),
                        oid=str(item.get("oid") or lfs.get("oid") or ""),
                    )
                )
            following = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', headers.get("Link") or "")
            if not following:
                break
            url = urljoin(url, following.group(1))
        return files

    def open_file(self, repo: str, revision: str, path: str, start: int = 0, end: Optional[int] = None):  # noqa: ANN201
        """Abre um arquivo do conjunto, inteiro ou só os bytes de ``start`` até ``end``."""
        url = f"{self.endpoint}/datasets/{quote(repo)}/resolve/{quote(revision, safe='')}/{quote(path)}"
        headers = {}
        if start or end is not None:
            headers["Range"] = f"bytes={start}-{'' if end is None else end - 1}"
        return self.open(url, headers)


def _server_error(error: HTTPError, url: str) -> HubError:
    headers = error.headers
    code = (headers.get("X-Error-Code") or "") if headers is not None else ""
    detail = (headers.get("X-Error-Message") or "") if headers is not None else ""
    if not detail:
        try:
            body = json.loads(error.read(4000).decode("utf-8", errors="replace"))
            if isinstance(body, dict) and isinstance(body.get("error"), str):
                detail = body["error"]
        except (ValueError, OSError, http.client.HTTPException):
            pass
    error.close()
    text = f"O Hugging Face respondeu {error.code} para {urlsplit(url).path}"
    if detail:
        text += f': "{detail.strip()}"'
    return HubError(text, error.code, code)


def _retry_after(headers: Any) -> Optional[float]:
    """Quantos segundos o servidor pediu para esperar, se pediu."""
    if headers is None:
        return None
    value = headers.get("Retry-After") or ""
    if not value.strip().isdigit():
        # Formato novo do Hugging Face:  RateLimit: "api";r=0;t=55  (t = segundos até liberar)
        match = re.search(r"\bt=(\d+)", headers.get("RateLimit") or "")
        value = match.group(1) if match else ""
    return float(value) if value.strip().isdigit() else None


def _bundled_certificates() -> Optional[ssl.SSLContext]:
    """A lista de autoridades certificadoras do pacote certifi, ou da cópia que vem com o pip."""
    candidates = []
    for package, relative in (("certifi", "cacert.pem"), ("pip", os.path.join("_vendor", "certifi", "cacert.pem"))):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            spec = None
        if spec is not None and spec.origin:
            candidates.append(os.path.join(os.path.dirname(spec.origin), relative))
    for path in candidates:
        if os.path.isfile(path):
            return ssl.create_default_context(cafile=path)
    return None


# ------------------------------------------------------------------ acesso e login


def _prompt_token(instructions: str) -> str:
    """Pede o token no terminal, sem mostrar o que foi digitado."""
    if not sys.stdin or not sys.stdin.isatty():
        return ""
    print(instructions)
    try:
        answer = getpass.getpass("Cole o token e aperte Enter (ele não aparece na tela): ")
    except EOFError:
        return ""
    return answer.strip().strip("\"'").strip()


def _prompt_retry(message: str) -> Optional[str]:
    """Mostra por que o acesso foi negado e espera a pessoa resolver no navegador.

    Devolve "" para tentar de novo com o mesmo token, um token novo para trocar,
    ou None quando não há terminal para perguntar.
    """
    if not sys.stdin or not sys.stdin.isatty():
        return None
    print(message)
    try:
        answer = getpass.getpass(
            "Quando resolver, aperte Enter para tentar de novo. Para usar outro token, cole-o e aperte "
            "Enter (ele não aparece na tela). Ctrl+C sai: "
        )
    except EOFError:
        return None
    return answer.strip().strip("\"'").strip()


def _prompt_save(path: Path) -> bool:
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        answer = input("Guardar o token neste computador, para não pedir de novo? [S/n] ").strip().lower()
    except EOFError:
        return False
    return answer in ("", "s", "sim", "y", "yes")


class _Access:
    """Cuida do login: pede o token quando o servidor exige e explica cada recusa."""

    def __init__(
        self,
        hub: Hub,
        repo: str,
        ask_token: Optional[Callable[[str], str]],
        save_token: Optional[bool],
        say: Callable[..., None],
        ask_retry: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self.hub = hub
        self.repo = repo
        self.page = f"{hub.endpoint}/datasets/{repo}"
        self.ask_token = _prompt_token if ask_token is None else ask_token
        self.ask_retry = _prompt_retry if ask_retry is None else ask_retry
        self.save_token = save_token
        self.say = say
        self.gated: Any = False  # False, "auto" (libera na hora) ou "manual" (o autor aprova)
        self.account = ""
        self.asked = 0
        self.refusals = 0

    def call(self, action: Callable[[], Any]) -> Any:
        """Roda ``action``; se o servidor negar o acesso, resolve o login e tenta de novo."""
        while True:
            try:
                return action()
            except NetworkError:
                raise
            except HubError as error:
                # Para visitantes o servidor responde "não existe" com 401, igual a um conjunto privado.
                if error.status not in (401, 403) or error.code == "RepoNotFound":
                    raise
                if error.status == 403 and self.hub.token:
                    self.denied(error)
                else:
                    self.login(error)

    def login(self, error: Optional[HubError] = None) -> None:
        """Consegue um token aceito pelo Hugging Face ou para com a explicação do que falta."""
        rejected = bool(self.hub.token)
        while self.asked < 3:
            self.asked += 1
            token = self.ask_token(self._instructions(rejected))
            if not token:
                break
            if self._accept(token):
                return
            rejected = True
        self.hub.token = None
        detail = f"\n({error})" if error is not None else ""
        raise HubError(self._instructions(rejected, final=True) + detail, getattr(error, "status", 401))

    def denied(self, error: HubError) -> None:
        """O token vale, mas a conta não tem acesso ao conjunto.

        No terminal, a recusa é explicada e o comando espera: dá tempo de aceitar as
        condições na página (ou de trocar de token) e seguir sem rodar tudo de novo.
        """
        self.refusals += 1
        if not self.account:  # token guardado de outra vez: diz de que conta ele é
            try:
                self.account = self.hub.whoami()
            except HubError:
                pass
        answer = self.ask_retry(self._not_allowed(error, waiting=True)) if self.refusals <= 5 else None
        if answer is None:
            raise HubError(self._not_allowed(error), error.status, error.code) from None
        if answer and not self._accept(answer):
            self.login()

    def _accept(self, token: str) -> bool:
        """Confere ``token`` com o Hugging Face. Se ele vale, passa a usá-lo e oferece guardar."""
        self.hub.token = token
        try:
            self.account = self.hub.whoami()
        except NetworkError:
            raise
        except HubError as failure:
            if failure.status != 401:
                raise
            return False
        self.say(f"Token aceito (conta {self.account})." if self.account else "Token aceito.")
        self._offer_to_save(token)
        return True

    def _offer_to_save(self, token: str) -> None:
        save = self.save_token
        if save is None:
            save = _prompt_save(token_path())
        if save:
            try:
                self.say(f"Token guardado em {store_token(token)}")
            except OSError as failure:
                self.say(f"Não consegui guardar o token ({failure}); ele vale só para esta vez.")

    def _instructions(self, rejected: bool, final: bool = False) -> str:
        lines = []
        if rejected:
            lines.append("O Hugging Face não aceitou o token. Confira se ele foi copiado inteiro (começa com hf_).")
            if not final:
                return lines[0]  # os passos já apareceram no primeiro pedido
        elif self.gated:
            lines.append("Este conjunto pede login: os arquivos só são liberados para quem aceitou as condições dele.")
        else:
            lines.append("O Hugging Face pediu login para este conjunto.")
        lines += [
            f"  1. Entre na sua conta, ou crie uma, em {self.hub.endpoint}/join",
            f"  2. Abra {self.page} e aceite as condições de acesso" if self.gated
            else f"  2. Confira se a sua conta abre a página {self.page}",
            f"  3. Crie um token do tipo \"Read\" em {self.hub.endpoint}/settings/tokens e copie",
        ]
        if final:
            lines.append(
                "Depois rode este mesmo comando em um terminal: ele pede o token e não mostra o que você cola. "
                "Não escreva o token no próprio comando."
            )
        return "\n".join(lines)

    def _not_allowed(self, error: HubError, waiting: bool = False) -> str:
        who = f" ({self.account})" if self.account else ""
        lines = [
            f"O Hugging Face reconheceu o token, mas não liberou este conjunto para a conta{who}.",
            f"  - Abra {self.page} logado nessa conta e aceite as condições de acesso.",
        ]
        if self.gated == "manual":
            lines.append("  - Neste conjunto o autor aprova cada pedido: depois de pedir, é preciso esperar a aprovação.")
        lines += [
            "  - Se o token é do tipo \"Fine-grained\", marque nele a permissão \"Read access to contents of all "
            "public gated repos you can access\". Um token do tipo \"Read\" já tem essa permissão.",
            f"({error})",
        ]
        if not waiting:
            lines.insert(-1, "Depois rode o mesmo comando de novo.")
        return "\n".join(lines)


# ------------------------------------------------------------- escolha dos arquivos


def select_files(
    files: Sequence[RemoteFile], include: Sequence[str] = (), exclude: Sequence[str] = ()
) -> Tuple[List[RemoteFile], Dict[str, int]]:
    """Separa os arquivos que viram texto de treino. Devolve (escolhidos, motivo -> quantos ficaram fora)."""
    left_out: Counter = Counter()
    wanted: List[RemoteFile] = []
    for file in files:
        name = file.path.rsplit("/", 1)[-1]
        if any(part.startswith(".") for part in file.path.split("/")):
            left_out["ocultos"] += 1
        elif not name.lower().endswith(DATA_EXTS):
            left_out["outros formatos"] += 1
        elif (include and not _matches(file.path, include)) or _matches(file.path, exclude):
            left_out["fora do filtro"] += 1
        elif file.size <= 0:
            left_out["vazios"] += 1
        else:
            wanted.append(file)
    # O mesmo arquivo costuma aparecer em mais de uma pasta. Fica a cópia de dentro
    # de uma pasta (o nome da pasta diz o assunto) e, entre elas, a de nome mais curto.
    unique: Dict[str, RemoteFile] = {}
    for file in sorted(wanted, key=lambda f: ("/" not in f.path, len(f.path), f.path)):
        unique.setdefault(file.oid or file.path, file)
    left_out["cópias repetidas"] = len(wanted) - len(unique)
    chosen = sorted(unique.values(), key=lambda f: f.path)
    if len(chosen) > MAX_FILES:
        left_out["além do limite de arquivos"] = len(chosen) - MAX_FILES
        chosen = _spread_over_folders(chosen, MAX_FILES)
    return chosen, {reason: count for reason, count in left_out.items() if count}


def _matches(path: str, patterns: Iterable[str]) -> bool:
    """``padrão`` pode ser o nome de uma pasta, de um arquivo, ou ter curingas (* e ?)."""
    lowered = path.lower()
    for pattern in patterns:
        pattern = pattern.strip().strip("/").lower()
        if not pattern:
            continue
        if (
            fnmatch.fnmatchcase(lowered, pattern)
            or fnmatch.fnmatchcase(lowered, pattern + "/*")
            or fnmatch.fnmatchcase(lowered.rsplit("/", 1)[-1], pattern)
        ):
            return True
    return False


def _folder(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else ""


def _spread_over_folders(files: Sequence[RemoteFile], count: int) -> List[RemoteFile]:
    """Escolhe ``count`` arquivos tirando um de cada pasta por vez."""
    groups: Dict[str, List[RemoteFile]] = {}
    for file in sorted(files, key=lambda f: f.path):
        groups.setdefault(_folder(file.path), []).append(file)
    picked: List[RemoteFile] = []
    turn = 0
    while len(picked) < count:
        added = False
        for name in sorted(groups):
            if turn < len(groups[name]) and len(picked) < count:
                picked.append(groups[name][turn])
                added = True
        if not added:
            break
        turn += 1
    return picked


# ------------------------------------------------------------------- o que já veio


class _Manifest:
    """O registro do que já foi baixado para uma pasta, para continuar de onde parou."""

    def __init__(self, folder: Path, repo: str, revision: str) -> None:
        self.folder = folder
        self.repo = repo
        self.revision = revision
        self.files: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def load(cls, folder: Path, repo: str, revision: str) -> "_Manifest":
        manifest = cls(folder, repo, revision)
        try:
            data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return manifest
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            return manifest
        if data.get("repo") != repo or data.get("revision", "main") != revision:
            raise HubError(
                f"A pasta {folder} já guarda outro conjunto ({data.get('repo')}, revisão {data.get('revision', 'main')}).\n"
                "Escolha outra pasta com --out."
            )
        try:
            outdated = int(data.get("converter") or 1) < CONVERTER
        except (TypeError, ValueError):
            outdated = True
        for path, entry in data["files"].items():
            if not isinstance(entry, dict) or (outdated and not entry.get("records")):
                continue
            # Um arquivo apagado à mão é baixado de novo.
            if not entry.get("records") or (folder / str(entry.get("out"))).is_file():
                manifest.files[path] = entry
        return manifest

    def save(self) -> None:
        data = {"repo": self.repo, "revision": self.revision, "converter": CONVERTER, "files": self.files}
        temp = self.folder / (MANIFEST + ".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(temp, self.folder / MANIFEST)

    def bytes_of(self, path: str) -> int:
        return int(self.files.get(path, {}).get("bytes", 0))

    def total_bytes(self) -> int:
        return sum(int(entry.get("bytes", 0)) for entry in self.files.values())

    def total_records(self) -> int:
        return sum(int(entry.get("records", 0)) for entry in self.files.values())

    def out_name(self, path: str) -> str:
        """O nome do arquivo local de um arquivo do conjunto (pasta e nome emendados)."""
        if path in self.files and self.files[path].get("out"):
            return str(self.files[path]["out"])
        stem = re.sub(r"\.(jsonl|ndjson|json)$", "", path, flags=re.IGNORECASE)
        stem = re.sub(r"[^\w.\-]+", "_", stem.replace("/", "__")).strip("._")[:150] or "arquivo"
        taken = {str(entry.get("out")).lower() for entry in self.files.values()}
        name, number = f"{stem}.jsonl", 1
        while name.lower() in taken:
            number += 1
            name = f"{stem}_{number}.jsonl"
        return name


# ------------------------------------------------------------------------ download


class _Body:
    """Lê o corpo de uma resposta em blocos, até um limite de bytes."""

    def __init__(self, response: Any, hub: Hub, limit: int) -> None:
        self.response = response
        self.hub = hub
        self.limit = limit
        self.read = 0
        self.cut = False  # parou pelo limite, não pelo fim do arquivo
        length = response.headers.get("Content-Length") or ""
        self.expected = int(length) if length.isdigit() else None

    def chunks(self) -> Iterator[bytes]:
        while True:
            try:
                chunk = self.response.read(_CHUNK)
            except (OSError, http.client.HTTPException) as error:
                raise NetworkError(f"A conexão caiu no meio do download: {error}") from None
            if not chunk:
                # Quando a conexão cai, a leitura em blocos do Python só devolve "acabou".
                # É o tamanho anunciado pelo servidor que mostra que faltou um pedaço.
                if self.expected is not None and self.read < self.expected:
                    raise NetworkError(
                        f"A conexão caiu no meio do download ({self.read} de {self.expected} bytes)."
                    )
                return
            self.read += len(chunk)
            self.hub.downloaded += len(chunk)
            yield chunk
            if self.read >= self.limit:
                self.cut = True
                return


def _after_first_line(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Descarta até a primeira quebra de linha: um trecho do meio começa com um registro cortado."""
    found = False
    for chunk in chunks:
        if found:
            yield chunk
            continue
        position = chunk.find(b"\n")
        if position >= 0:
            found = True
            yield chunk[position + 1 :]


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


class _Fetcher:
    """Baixa arquivos do conjunto e grava o texto dos registros, um arquivo local por arquivo remoto."""

    def __init__(
        self, hub: Hub, access: _Access, repo: str, revision: str, folder: Path, manifest: _Manifest, say: Callable[..., None]
    ) -> None:
        self.hub = hub
        self.access = access
        self.repo = repo
        self.revision = revision
        self.folder = folder
        self.manifest = manifest
        self.say = say
        self.ranges_work = True
        self.seen: Dict[bytes, str] = {}  # registro -> arquivo que já o trouxe
        self.owned: Dict[str, Set[bytes]] = {}
        self.duplicates = 0
        self.invalid = 0
        self.unknown: Dict[str, str] = {}  # arquivo sem registros aproveitáveis -> campos que ele tinha
        self.failed: List[str] = []
        self.on_progress: Callable[[int], None] = lambda extra: None
        self._load_seen()

    def _load_seen(self) -> None:
        """Os registros de uma rodada anterior também contam para não repetir texto."""
        for path, entry in self.manifest.files.items():
            if not entry.get("records"):
                continue
            keys: Set[bytes] = set()
            try:
                with open(self.folder / str(entry["out"]), "r", encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            keys.add(_digest(json.loads(line)["text"]))
                        except (ValueError, KeyError, TypeError):
                            continue
            except OSError:
                continue
            self.owned[path] = keys
            for key in keys:
                self.seen.setdefault(key, path)

    def take(self, file: RemoteFile, limit: float) -> Dict[str, Any]:
        """Baixa de ``file`` até ``limit`` bytes de texto e troca o arquivo local pelo resultado."""
        previous = self.manifest.files.get(file.path)
        name = self.manifest.out_name(file.path)
        temp = self.folder / (name + ".tmp")
        result: Optional[Dict[str, Any]] = None
        keys: Dict[bytes, None] = {}
        try:
            for attempt in range(1, _ATTEMPTS + 1):
                try:
                    try:
                        result, keys = self._convert(file, limit, temp, segmented=True)
                    except _Unsegmented:
                        result, keys = self._convert(file, limit, temp, segmented=False)
                    break
                except NetworkError:
                    if attempt == _ATTEMPTS:
                        raise
                    time.sleep(2**attempt)
        except BaseException:
            temp.unlink(missing_ok=True)  # nada pela metade fica na pasta, nem com Ctrl+C
            raise
        assert result is not None
        if previous is not None and result["bytes"] <= int(previous.get("bytes", 0)) and not result["complete"]:
            temp.unlink(missing_ok=True)  # não rendeu mais do que já havia: fica o que estava
            return previous
        if result["records"]:
            os.replace(temp, self.folder / name)
        else:
            temp.unlink(missing_ok=True)
        for key in self.owned.pop(file.path, ()):
            if self.seen.get(key) == file.path:
                del self.seen[key]
        self.owned[file.path] = set(keys)
        for key in keys:
            self.seen.setdefault(key, file.path)
        entry = {"out": name, "bytes": result["bytes"], "records": result["records"], "complete": result["complete"]}
        self.manifest.files[file.path] = entry
        self.manifest.save()
        return entry

    def _spans(self, file: RemoteFile, limit: float) -> List[Tuple[int, Optional[int]]]:
        """Os trechos de ``file`` a ler: o arquivo todo a partir do começo, ou pedaços espalhados."""
        whole: List[Tuple[int, Optional[int]]] = [(0, None)]
        if not self.ranges_work or not file.path.lower().endswith(LINE_EXTS) or file.size < _MIN_SPAN_FILE:
            return whole
        count = int(min(_MAX_SPANS, file.size // _SPAN_BYTES, limit // _MIN_SPAN_TEXT))
        if count < 2:
            return whole
        step = file.size // count
        return [(index * step, file.size if index == count - 1 else (index + 1) * step) for index in range(count)]

    def _convert(
        self, file: RemoteFile, limit: float, temp: Path, segmented: bool
    ) -> Tuple[Dict[str, Any], Dict[bytes, None]]:
        spans = self._spans(file, limit) if segmented else [(0, None)]
        keys: Dict[bytes, None] = {}
        taken = records = 0
        complete = True
        base_progress = 0
        with open(temp, "w", encoding="utf-8", newline="\n") as handle:
            for index, (start, end) in enumerate(spans):
                # O que um trecho não rendeu fica para os seguintes.
                quota = limit * (index + 1) / len(spans) - taken
                if quota <= 0:
                    complete = False
                    continue
                part = self._read_span(file, start, end, quota, handle, keys, base_progress)
                taken += part["bytes"]
                records += part["records"]
                base_progress = taken
                complete = complete and part["ended"]
                if len(spans) > 1 and index == 0 and not part["line_delimited"]:
                    # Sem um registro por linha não dá para saber onde um registro
                    # começa no meio do arquivo.
                    self.on_progress(-taken)
                    raise _Unsegmented()
        return {"bytes": taken, "records": records, "complete": complete}, keys

    def _read_span(
        self,
        file: RemoteFile,
        start: int,
        end: Optional[int],
        quota: float,
        handle: Any,
        keys: Dict[bytes, None],
        already: int,
    ) -> Dict[str, Any]:
        try:
            response = self.access.call(lambda: self.hub.open_file(self.repo, self.revision, file.path, start, end))
        except NetworkError:
            raise
        except HubError as error:
            if (start or end is not None) and error.status not in (401, 403, 404):
                # O servidor recusou o pedido de um trecho: este arquivo é lido só do começo.
                if 400 <= error.status < 500:
                    self.ranges_work = False  # e os próximos também
                self.on_progress(-already)
                raise _Unsegmented() from None
            raise
        taken = records = 0
        stopped = False
        try:
            if start and response.status != 206:
                self.ranges_work = False  # o servidor mandou o arquivo desde o começo
                self.on_progress(-already)
                raise _Unsegmented()
            body = _Body(response, self.hub, max(_MIN_SOURCE, int(quota * _SOURCE_PER_TEXT)))
            chunks: Iterable[bytes] = body.chunks()
            if start:
                chunks = _after_first_line(chunks)
            scanner = JsonObjectScanner()
            for value in scanner.scan(chunks):
                found = False
                for text in iter_texts(value):
                    found = True
                    key = _digest(text)
                    if key in keys or self.seen.get(key, file.path) != file.path:
                        self.duplicates += 1
                        continue
                    keys[key] = None
                    handle.write(json.dumps({"text": text}, ensure_ascii=False))
                    handle.write("\n")
                    size = len(text.encode("utf-8"))
                    taken += size
                    records += 1
                    self.on_progress(size)
                if not found and file.path not in self.unknown:
                    self.unknown[file.path] = describe_keys(value)
                if taken >= quota:
                    stopped = True
                    break
            self.invalid += scanner.invalid
        except NetworkError:
            self.on_progress(-(already + taken))
            raise
        finally:
            response.close()
        if records:
            self.unknown.pop(file.path, None)
        return {
            "bytes": taken,
            "records": records,
            "ended": not stopped and not body.cut,
            "line_delimited": scanner.objects > 0 and scanner.multiline == 0,
        }


# ------------------------------------------------------------------------- comando


def fetch_dataset(
    reference: str,
    out_dir: Union[str, Path, None] = None,
    max_mb: float = 30.0,
    include: Sequence[str] = (),
    exclude: Sequence[str] = (),
    revision: str = "main",
    list_only: bool = False,
    token: Optional[str] = None,
    ask_token: Optional[Callable[[str], str]] = None,
    save_token: Optional[bool] = None,
    verbose: bool = True,
    ask_retry: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Baixa até ``max_mb`` megabytes de texto do conjunto ``reference`` para ``out_dir``.

    ``reference`` é o endereço da página do conjunto ou ``dono/conjunto``.
    ``include`` e ``exclude`` filtram por pasta ou nome de arquivo (aceitam ``*``).
    ``ask_token`` é chamado quando o servidor exige login e nenhum token foi
    achado; por padrão pergunta no terminal. ``ask_retry`` é chamado quando o
    token vale mas a conta não tem acesso: devolve "" para tentar de novo, um
    token novo, ou None para desistir. Devolve um resumo do que foi feito.
    """
    say = print if verbose else (lambda *args, **kwargs: None)
    if max_mb <= 0:
        raise ValueError("--max-mb precisa ser maior que zero.")
    hub = Hub(token=token or stored_token())
    repo = dataset_id(reference, hub.endpoint)
    access = _Access(hub, repo, ask_token, save_token, say, ask_retry)

    try:
        info = access.call(lambda: hub.dataset_info(repo))
        access.gated = info.get("gated") or False
        files = access.call(lambda: hub.list_files(repo, revision))
    except HubError as error:
        if error.status == 404 or error.code == "RepoNotFound":
            raise HubError(
                f"Não achei o conjunto {repo} (revisão {revision}) no Hugging Face. Confira o endereço.\n"
                "Se o conjunto existe e é privado, a mr.klaus precisa do token da sua conta na variável "
                f"de ambiente HF_TOKEN.\n({error})",
                404,
            ) from None
        raise
    chosen, left_out = select_files(files, include, exclude)
    total_size = sum(file.size for file in files)
    say(f"Conjunto {repo}: {len(files)} arquivos, {_megabytes(total_size)} no total.")
    summary: Dict[str, Any] = {"repo": repo, "files": len(files), "chosen": len(chosen), "left_out": left_out}

    if list_only:
        _print_listing(chosen, left_out, say, _other_formats(files))
        return summary
    if not chosen:
        raise HubError(
            "Não achei neste conjunto arquivos que a mr.klaus saiba ler (.json ou .jsonl)"
            + (" com esse filtro" if include or exclude else "")
            + ".\nFicaram de fora: "
            + (", ".join(f"{count} {reason}" for reason, count in left_out.items()) or "nada")
            + ".\nVeja o que o conjunto tem com:  mrklaus fetch " + repo + " --list"
        )

    folder = Path(out_dir) if out_dir else Path(DEFAULT_FOLDER) / repo.replace("/", "__")
    manifest = _Manifest.load(folder, repo, revision)
    budget = int(max_mb * 1e6)
    slack = max(32_000, budget // 200)
    total = manifest.total_bytes()
    known = {file.path for file in chosen}
    fresh = sorted((f for f in chosen if f.path not in manifest.files), key=lambda f: (f.size, f.path))
    partial = sorted(
        (f for f in chosen if f.path in manifest.files and not manifest.files[f.path].get("complete")),
        key=lambda f: (f.size, f.path),
    )
    summary.update(folder=str(folder), bytes=total, records=manifest.total_records(), downloaded=0)
    queue = fresh + partial
    if budget - total <= slack or not queue:
        if total <= 0:
            raise HubError(_NO_TEXT)
        reason = "já tem tudo o que os arquivos do conjunto rendem" if budget - total > slack else f"já tem {_megabytes(total)} de texto"
        say(f"Nada a baixar: a pasta {folder}/ {reason}.")
        say(_next_step(folder))
        return summary

    if access.gated and not hub.token:
        access.login()
    folder.mkdir(parents=True, exist_ok=True)
    detail = f" ({left_out['cópias repetidas']} cópias repetidas ficaram de fora)" if left_out.get("cópias repetidas") else ""
    say(
        f"Vou ler {len(queue)} arquivo(s) .json/.jsonl{detail} e baixar só o necessário para juntar "
        f"{_megabytes(budget)} de texto em {folder}/."
    )
    if left_out.get("outros formatos"):
        say(
            f"  O conjunto tem mais {left_out['outros formatos']} arquivo(s) de outros formatos, "
            f"que a mr.klaus não lê: {_other_formats(files)}."
        )
    fetcher = _Fetcher(hub, access, repo, revision, folder, manifest, say)
    bar = Progress("Baixando e convertendo", enabled=verbose)
    shown = [total]

    def on_progress(extra: int) -> None:
        shown[0] += extra
        bar.update(min(max(shown[0], 0), budget), budget)

    fetcher.on_progress = on_progress
    failures_in_a_row = 0
    try:
        for round_number in range(4):
            room = budget - total
            # Uma rodada extra relê os arquivos grandes desde o começo: só vale por uma sobra razoável.
            if not queue or room <= (slack if round_number == 0 else max(slack, budget // 20)):
                break
            unfinished: List[RemoteFile] = []
            for index, file in enumerate(queue):
                room = budget - total
                if room <= slack:
                    unfinished.extend(queue[index:])
                    break
                before = manifest.bytes_of(file.path)
                # O espaço que resta é repartido de modo a igualar o que cada arquivo da
                # fila entrega: quem cabe inteiro vem inteiro (a fila vai do menor para o
                # maior) e a sobra dele fica para os seguintes.
                limit = _water_level([manifest.bytes_of(other.path) for other in queue[index:]], room)
                if limit <= before * 1.05 + 16_000:
                    unfinished.append(file)  # já tem a parte dele; reler para ganhar quase nada não vale
                    continue
                shown[0] = total - before
                try:
                    entry = fetcher.take(file, limit)
                except HubError as error:
                    # Login negado vale para o conjunto inteiro: para. Outras falhas são do
                    # arquivo (ou da conexão naquele momento): ele fica para a próxima vez.
                    if error.status in (401, 403):
                        raise
                    failures_in_a_row += 1
                    fetcher.failed.append(file.path)
                    if failures_in_a_row >= 3:
                        raise
                    say(f"\n  Aviso: não consegui baixar {file.path} ({str(error).splitlines()[0]}). Sigo com os outros.")
                    continue
                failures_in_a_row = 0
                total += int(entry["bytes"]) - before
                if not entry.get("complete"):
                    unfinished.append(file)
            queue = unfinished
        if budget - total <= slack:
            bar.update(budget, budget)  # o que falta é menos que um registro: a barra fecha cheia
    finally:
        bar.close()
        summary.update(
            bytes=manifest.total_bytes(),
            records=manifest.total_records(),
            downloaded=hub.downloaded,
            duplicates=fetcher.duplicates,
            failed=list(fetcher.failed),
        )

    used = sum(1 for path, entry in manifest.files.items() if entry.get("records") and path in known)
    say(
        f"Pronto: {_megabytes(manifest.total_bytes())} de texto em {manifest.total_records()} registros, "
        f"de {used} arquivo(s), em {folder}/ (foram baixados {_megabytes(hub.downloaded)})."
    )
    if fetcher.duplicates:
        say(f"  Registros repetidos que ficaram de fora: {fetcher.duplicates}.")
    if fetcher.invalid:
        say(f"  Trechos que não eram JSON válido e foram pulados: {fetcher.invalid}.")
    empty = {path: keys for path, keys in fetcher.unknown.items() if not manifest.files.get(path, {}).get("records")}
    if empty:
        say(f"  {len(empty)} arquivo(s) não tinham registros em formato conhecido. Por exemplo:")
        for path, keys in list(empty.items())[:5]:
            say(f"    {path} (campos: {keys})")
    if fetcher.failed:
        say(f"  {len(fetcher.failed)} arquivo(s) falharam no download. Rode o mesmo comando de novo para tentar outra vez.")
    if manifest.total_bytes() <= 0 and not fetcher.failed:
        raise HubError(_NO_TEXT)  # sem texto não há o que preparar: a fila de comandos para aqui
    if manifest.total_bytes() < budget - max(slack, budget // 20) and not fetcher.failed:
        say("  O conjunto rendeu menos texto que o pedido: isso é tudo o que os arquivos escolhidos têm.")
    say(_next_step(folder))
    return summary


_NO_TEXT = (
    "Os arquivos lidos deste conjunto não renderam nenhum texto: a mr.klaus não reconheceu o formato dos "
    "registros.\nEla entende conversas (conversations, messages), pares de pergunta e resposta "
    "(instruction/output, question/answer, prompt/response) e texto corrido (text, content)."
)


def _next_step(folder: Path) -> str:
    """O comando seguinte, com pastas próprias para o dataset deste conjunto não cair sobre outro."""
    command = f"mrklaus prepare --input {shlex.quote(str(folder))}"
    if folder.name:
        command += f" --out {shlex.quote('processado/' + folder.name)}"
    return f"Próximo passo:  {command}"


def _water_level(amounts: Sequence[int], room: float) -> float:
    """O nível até onde encher os arquivos, dos mais vazios aos mais cheios, gastando ``room``.

    ``amounts`` é quanto texto cada arquivo já entregou. Como água em copos
    ligados: os mais vazios sobem primeiro, e todos os que subiram param no mesmo nível.
    """
    ordered = sorted(amounts)
    below = 0  # soma dos que estão sendo enchidos
    for count, amount in enumerate(ordered, start=1):
        below += amount
        following = ordered[count] if count < len(ordered) else float("inf")
        if following * count - below >= room:
            return (room + below) / count
    return float("inf")


def _megabytes(size: float) -> str:
    if size >= 1e9:
        return f"{size / 1e9:.1f}".replace(".", ",") + " GB"
    if size < 1e5:
        return f"{size / 1e3:.0f} kB"
    return f"{size / 1e6:.1f}".replace(".", ",") + " MB"


def _other_formats(files: Sequence[RemoteFile], limit: int = 5) -> str:
    """Os formatos que a mr.klaus não lê, do mais comum ao mais raro: ".gz 2798, .txt 2798, .md 66"."""
    counts: Counter = Counter()
    for file in files:
        parts = file.path.split("/")
        name = parts[-1].lower()
        if any(part.startswith(".") for part in parts) or name.endswith(DATA_EXTS):
            continue
        counts["." + name.rsplit(".", 1)[-1] if "." in name else "sem extensão"] += 1
    common = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    return ", ".join(f"{name} {count}" for name, count in common[:limit]) + (", ..." if len(common) > limit else "")


def _print_listing(
    chosen: Sequence[RemoteFile], left_out: Dict[str, int], say: Callable[..., None], others: str = ""
) -> None:
    groups: Dict[str, List[RemoteFile]] = {}
    for file in chosen:
        groups.setdefault(_folder(file.path) or "(raiz)", []).append(file)
    say(f"Arquivos que a mr.klaus sabe ler (.json e .jsonl): {len(chosen)}, {_megabytes(sum(f.size for f in chosen))}.")
    if groups:
        width = max(len(name) for name in groups)
        say(f"  {'pasta'.ljust(width)}  arquivos    tamanho")
        for name in sorted(groups):
            size = sum(file.size for file in groups[name])
            say(f"  {name.ljust(width)}  {len(groups[name]):>8}  {_megabytes(size):>9}")
    if left_out:
        notes = {"outros formatos": f" ({others})"} if others else {}
        say(
            "Ficaram de fora: "
            + ", ".join(f"{count} {reason}{notes.get(reason, '')}" for reason, count in left_out.items())
            + "."
        )
    say("Para baixar só algumas pastas:  mrklaus fetch ... --include pasta1 pasta2")
