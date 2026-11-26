"""Um Hugging Face de mentira, rodando nesta máquina, para testar o ``mrklaus fetch`` sem internet.

Imita o que o comando usa do servidor de verdade: a lista de arquivos em
páginas, o conjunto que pede login e aceite das condições, os dois tipos de
redirecionamento (os arquivos pequenos vão para outro caminho do próprio
servidor, com endereço relativo; os grandes, para outro servidor), os pedidos de
um trecho do arquivo (``Range``) e os erros com ``X-Error-Code``.
"""

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit


def blob_id(content: bytes) -> str:
    """O identificador que o git dá a um conteúdo: cópias iguais têm o mesmo."""
    return hashlib.sha1(b"blob %d\x00" % len(content) + content).hexdigest()


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Quem pediu fecha a conexão assim que tem o que queria: isso não é erro do servidor.
        if not isinstance(sys.exc_info()[1], (OSError, ValueError)):
            super().handle_error(request, client_address)


class FakeHub:
    """Sobe dois servidores: o "Hugging Face" e o servidor dos arquivos grandes.

    ``files`` é ``{caminho: bytes}`` do conjunto ``repo``. ``big`` lista os
    caminhos entregues pelo segundo servidor. ``accounts`` é ``{token: (nome,
    aceitou_as_condições)}``. ``ranges`` diz o que fazer com um pedido de trecho:
    atender (True), ignorar e mandar o arquivo inteiro (False) ou recusar com
    erro ("refuse").
    """

    def __init__(self, files, repo="dona/conjunto", gated=False, big=(), accounts=None, page_size=1000, ranges=True):
        self.files = dict(files)
        self.repo = repo
        self.commit = hashlib.sha1(repo.encode()).hexdigest()  # a versão para onde "main" aponta
        self.gated = gated
        self.big = set(big)
        self.accounts = dict(accounts or {})
        self.page_size = page_size
        self.ranges = ranges
        self.drop = {}  # caminho -> quantas vezes derrubar a conexão no meio da resposta
        self.rate_limited = 0  # quantos pedidos de arquivo responder com 429 antes de atender
        self.requests = []  # (servidor, caminho pedido, cabeçalhos)
        self._servers = []

    # -- ciclo de vida

    def __enter__(self):
        self.cdn = self._serve(self._cdn_handler())
        self.main = self._serve(self._main_handler())
        self.url = "http://127.0.0.1:%d" % self.main.server_address[1]
        self.cdn_url = "http://127.0.0.1:%d" % self.cdn.server_address[1]
        return self

    def __exit__(self, *exc):
        for server in self._servers:
            server.shutdown()
            server.server_close()

    def _serve(self, handler):
        server = _Server(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self._servers.append(server)
        return server

    # -- consultas para os testes

    def paths(self, server="hub", prefix=""):
        return [path for name, path, _ in self.requests if name == server and path.startswith(prefix)]

    def downloads(self):
        """Os caminhos de arquivo pedidos, na ordem, com o Range de cada pedido."""
        marker = f"/datasets/{self.repo}/resolve/main/"
        return [
            (unquote(path.split(marker, 1)[1]), headers.get("Range"))
            for name, path, headers in self.requests
            if name == "hub" and marker in path
        ]

    # -- servidores

    def _send_body(self, handler, path, content):
        """Envia ``content`` inteiro ou o trecho pedido em Range."""
        body = content
        wanted = handler.headers.get("Range")
        if wanted and self.ranges == "refuse":
            return self._error(handler, 416, "", "Range Not Satisfiable")
        if wanted and self.ranges:
            first, _, last = wanted.split("=", 1)[1].partition("-")
            start = int(first)
            end = min(int(last), len(content) - 1) if last else len(content) - 1
            body = content[start : end + 1]
            handler.send_response(206)
            handler.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, len(content)))
        else:
            handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Content-Type", "application/octet-stream")
        handler.end_headers()
        if self.drop.get(path, 0) > 0:
            self.drop[path] -= 1
            handler.wfile.write(body[: len(body) // 2])
            handler.wfile.flush()
            handler.connection.close()  # a conexão cai no meio do arquivo
            handler.close_connection = True
            return
        try:
            for offset in range(0, len(body), 8192):
                handler.wfile.write(body[offset : offset + 8192])
        except OSError:
            handler.close_connection = True  # quem pediu fechou antes do fim: já tinha o que queria

    def _error(self, handler, status, code, message):
        body = json.dumps({"error": message}).encode()
        handler.send_response(status)
        handler.send_header("X-Error-Code", code)
        handler.send_header("X-Error-Message", message)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _json(self, handler, data, headers=()):
        body = json.dumps(data).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(body)

    def _account(self, handler):
        """(token enviado, conta) - a conta é None quando o token não existe."""
        header = handler.headers.get("Authorization") or ""
        token = header[7:] if header.startswith("Bearer ") else ""
        return token, self.accounts.get(token)

    def _main_handler(self):
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                parts = urlsplit(self.path)
                hub.requests.append(("hub", self.path, dict(self.headers)))
                token, account = hub._account(self)
                if token and account is None:
                    return hub._error(self, 401, "", "Invalid credentials in Authorization header")
                if parts.path == "/api/whoami-v2":
                    if account is None:
                        return hub._error(self, 401, "", "Invalid username or password.")
                    return hub._json(self, {"name": account[0], "type": "user"})
                api = f"/api/datasets/{hub.repo}"
                if parts.path == api:
                    return hub._json(self, {"id": hub.repo, "gated": hub.gated, "private": False})
                if parts.path.startswith(api + "/tree/"):
                    if unquote(parts.path[len(api) + 6 :]) != "main":
                        return hub._error(self, 404, "RevisionNotFound", "Invalid rev id")
                    return self.tree(parse_qs(parts.query))
                marker = f"/datasets/{hub.repo}/resolve/main/"
                if parts.path.startswith(marker):
                    return self.resolve(unquote(parts.path[len(marker) :]), account)
                cache = f"/api/resolve-cache/datasets/{hub.repo}/{hub.commit}/"
                if parts.path.startswith(cache):
                    return self.resolve(unquote(parts.path[len(cache) :]), account, redirected=True)
                if parts.path.startswith("/api/datasets/") or parts.path.startswith("/datasets/"):
                    # Como o servidor de verdade: para visitantes, "não existe" e "é privado" dão no mesmo.
                    status = 404 if account else 401
                    return hub._error(self, status, "RepoNotFound", "Repository not found")
                return hub._error(self, 404, "", "Not found")

            def tree(self, query):
                entries = [{"type": "directory", "oid": "0" * 40, "size": 0, "path": name}
                           for name in sorted({p.split("/")[0] for p in hub.files if "/" in p})]
                for path in sorted(hub.files):
                    content = hub.files[path]
                    entry = {"type": "file", "oid": blob_id(content), "size": len(content), "path": path}
                    if path in hub.big:
                        # Arquivo grande: o git guarda só um ponteiro, e a lista traz também os dados dele.
                        entry["lfs"] = {"oid": hashlib.sha256(content).hexdigest(), "size": len(content), "pointerSize": 134}
                        entry["xetHash"] = hashlib.sha256(b"xet" + content).hexdigest()
                    entries.append(entry)
                start = int(query.get("cursor", ["0"])[0])
                page = entries[start : start + hub.page_size]
                headers = []
                if start + hub.page_size < len(entries):
                    following = f"{hub.url}/api/datasets/{hub.repo}/tree/main?recursive=true&cursor={start + hub.page_size}"
                    headers.append(("Link", f'<{following}>; rel="next"'))
                return hub._json(self, page, headers)

            def resolve(self, path, account, redirected=False):
                # As duas etapas conferem o login: o token precisa seguir no redirecionamento.
                if hub.gated:
                    if account is None:
                        return hub._error(
                            self, 401, "GatedRepo",
                            f"Access to dataset {hub.repo} is restricted. You must have access to it and be "
                            "authenticated to access it. Please log in.",
                        )
                    if not account[1]:
                        return hub._error(
                            self, 403, "GatedRepo",
                            f"Access to dataset {hub.repo} is restricted and you are not in the authorized list. "
                            f"Visit {hub.url}/datasets/{hub.repo} to ask for access.",
                        )
                if path not in hub.files:
                    return hub._error(self, 404, "EntryNotFound", "Entry not found")
                if redirected:
                    return hub._send_body(self, path, hub.files[path])
                if hub.rate_limited > 0:
                    hub.rate_limited -= 1
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path in hub.big:
                    self.send_response(302)
                    self.send_header("Location", f"{hub.cdn_url}/blob/{blob_id(hub.files[path])}?assinatura=ok")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                # Arquivo pequeno: o servidor de verdade responde com um endereço relativo,
                # dentro dele mesmo, que já traz a versão exata do conjunto.
                etag = quote('"%s"' % blob_id(hub.files[path]))
                self.send_response(307)
                self.send_header("Location", f"/api/resolve-cache/datasets/{hub.repo}/{hub.commit}/{quote(path)}?etag={etag}")
                self.send_header("Content-Length", "0")
                self.end_headers()

        return Handler

    def _cdn_handler(self):
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                parts = urlsplit(self.path)
                hub.requests.append(("cdn", self.path, dict(self.headers)))
                if self.headers.get("Authorization"):
                    # O servidor dos arquivos grandes recusa pedidos com duas autorizações.
                    return hub._error(self, 400, "", "Only one auth mechanism allowed")
                if parse_qs(parts.query).get("assinatura") != ["ok"]:
                    return hub._error(self, 403, "", "Missing signature")
                wanted = parts.path.rsplit("/", 1)[-1]
                for path, content in hub.files.items():
                    if blob_id(content) == wanted:
                        return hub._send_body(self, path, content)
                return hub._error(self, 404, "", "Not found")

        return Handler
