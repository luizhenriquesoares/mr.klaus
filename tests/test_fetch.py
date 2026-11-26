"""O ``mrklaus fetch`` contra um Hugging Face de mentira (ver fake_hub.py): nenhum teste usa a internet."""

import io
import json
import os
import random
import stat
import sys

import pytest

from mrklaus import cli, hub
from mrklaus.data import prepare_dataset
from mrklaus.hub import MANIFEST, HubError, RemoteFile, dataset_id, fetch_dataset, select_files
from mrklaus.records import iter_file_texts

from conftest import WORDS
from fake_hub import FakeHub

REPO = "dona/conjunto"
# De propósito sem o formato de um token de verdade (hf_ e 34 letras): os detectores de
# segredos do GitHub não podem confundir este valor com uma senha vazada.
TOKEN = "token-de-mentira-que-nunca-pode-aparecer"


def sentence(rng, size):
    return " ".join(rng.choice(WORDS) for _ in range(size)).capitalize() + "."


def qa(index, rng, size=60):
    return {"Instruction": f"Pergunta número {index}: " + sentence(rng, 8), "Input": "", "Output": sentence(rng, size)}


def chat(index, rng, size=60):
    return {
        "conversations": [
            {"from": "system", "value": "Você é um perito."},
            {"from": "human", "value": f"Conversa número {index}: " + sentence(rng, 8)},
            {"from": "gpt", "value": sentence(rng, size)},
        ]
    }


def as_lines(records):
    return ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode()


def as_list(records):
    return json.dumps(records, ensure_ascii=False, indent=1).encode()


def sample_files(seed=0, small=8, big_records=4000):
    """Um conjunto parecido com os de verdade: muitos arquivos pequenos, com cópias, e poucos enormes."""
    rng = random.Random(seed)
    files = {}
    for index in range(small):
        folder = ("redes", "nuvem", "forense")[index % 3]
        content = as_list([qa(index * 100 + k, rng) for k in range(4 + index)])
        files[f"{folder}/{folder}__tema{index}.json"] = content
        files[f"{folder}__tema{index}.json"] = content  # a mesma coisa de novo, na raiz
    files["nuvem/grande.jsonl"] = as_lines([chat(k, rng, 80) for k in range(big_records)])
    files["mestre.jsonl"] = as_lines([qa(50_000 + k, rng, 80) for k in range(big_records)])
    files["README.md"] = b"# leia-me"
    files[".config.json"] = b'{"text": "arquivo oculto"}'
    files["forense/imagem.tar.gz"] = b"\x1f\x8b" + bytes(500)
    files["forense/vazio.json"] = b""
    return files


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """Sobe o servidor de mentira e aponta a mr.klaus para ele, sem tocar no token de verdade da máquina."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(hub.time, "sleep", lambda seconds: None)
    # Nenhum teste fica esperando alguém digitar, nem com "pytest -s" em um terminal.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    running = []

    def start(files, **options):
        server = FakeHub(files, repo=REPO, **options).__enter__()
        running.append(server)
        monkeypatch.setenv("HF_ENDPOINT", server.url)
        return server

    yield start
    for server in running:
        server.__exit__()


def never_ask(instructions):
    raise AssertionError("não era para pedir token")


def texts_in(folder):
    found = {}
    for path in sorted(folder.glob("*.jsonl")):
        found[path.name] = list(iter_file_texts(path))
    return found


# ------------------------------------------------------------------ nomes e seleção


def test_dataset_reference():
    for reference in (
        "https://huggingface.co/datasets/Vyber07/cyber-security",
        "https://huggingface.co/datasets/Vyber07/cyber-security/",
        "https://huggingface.co/datasets/Vyber07/cyber-security/tree/main/web-security",
        "https://huggingface.co/datasets/Vyber07/cyber-security/viewer?row=3",
        "huggingface.co/datasets/Vyber07/cyber-security",
        "http://hf.co/datasets/Vyber07/cyber-security",
        "datasets/Vyber07/cyber-security",
        " Vyber07/cyber-security ",
    ):
        assert dataset_id(reference) == "Vyber07/cyber-security"
    assert dataset_id("squad") == "squad"
    with pytest.raises(HubError, match="não é de um conjunto de dados"):
        dataset_id("https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct")
    with pytest.raises(HubError, match="exemplo.com"):
        dataset_id("https://exemplo.com/datasets/a/b")
    for bad in ("", "a/b/c", "com espaço/x", "https://huggingface.co/datasets/"):
        with pytest.raises(HubError):
            dataset_id(bad)


def test_file_selection():
    files = [
        RemoteFile("redes/redes__a.json", 300, "A"),
        RemoteFile("redes__a.json", 300, "A"),  # cópia de redes/redes__a.json
        RemoteFile("redes/a.json", 300, "A"),  # outra cópia, de nome mais curto
        RemoteFile("redes/b.JSONL", 500, "B"),
        RemoteFile("nuvem/c.ndjson", 700, "C"),
        RemoteFile("solto.json", 100, "D"),
        RemoteFile("vazio.json", 0, "E"),
        RemoteFile(".oculto.json", 100, "F"),
        RemoteFile("nuvem/.git/x.json", 100, "G"),
        RemoteFile("README.md", 100, "H"),
        RemoteFile("nuvem/tabela.parquet", 100, "I"),
    ]
    chosen, left_out = select_files(files)
    assert [file.path for file in chosen] == ["nuvem/c.ndjson", "redes/a.json", "redes/b.JSONL", "solto.json"]
    assert left_out == {"ocultos": 2, "outros formatos": 2, "vazios": 1, "cópias repetidas": 2}

    def paths(**filters):
        return [file.path for file in select_files(files, **filters)[0]]

    assert paths(include=["redes"]) == ["redes/a.json", "redes/b.JSONL"]
    assert paths(include=["REDES/", "solto.json"]) == ["redes/a.json", "redes/b.JSONL", "solto.json"]
    assert paths(include=["*.jsonl"]) == ["redes/b.JSONL"]
    assert paths(exclude=["redes", "*.ndjson"]) == ["redes__a.json", "solto.json"]
    assert paths(include=["nada"]) == []

    # Arquivos demais: usa uma parte, tirando um de cada pasta por vez.
    many = [RemoteFile(f"p{index % 7}/f{index:04d}.json", 10 + index, str(index)) for index in range(hub.MAX_FILES + 50)]
    chosen, left_out = select_files(many)
    assert len(chosen) == hub.MAX_FILES and left_out == {"além do limite de arquivos": 50}
    assert len({file.path.split("/")[0] for file in chosen[:7]}) == 7


# ------------------------------------------------------------------------ download


def test_small_files_come_whole_and_the_rest_is_shared(serve, tmp_path, capsys):
    files = sample_files()
    server = serve(files, page_size=5, big=["nuvem/grande.jsonl", "mestre.jsonl"])
    out = tmp_path / "dados" / "c"
    summary = fetch_dataset(f"{server.url}/datasets/{REPO}", out_dir=out, max_mb=0.8, ask_token=never_ask)

    budget = 800_000
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    entries = manifest["files"]
    assert manifest["repo"] == REPO and len(entries) == 10
    assert summary["chosen"] == 10 and summary["left_out"]["cópias repetidas"] == 8
    # O orçamento é respeitado (o último registro pode passar um pouco) e preenchido.
    assert budget - 40_000 < summary["bytes"] < budget + 2_000
    assert summary["bytes"] == sum(len(text.encode()) for texts in texts_in(out).values() for text in texts)
    # Os pequenos vieram inteiros; os dois grandes dividiram o resto por igual.
    small = {path: entry for path, entry in entries.items() if "tema" in path}
    assert len(small) == 8 and all(entry["complete"] for entry in small.values())
    assert all("/" in path for path in small)  # das cópias, ficou a de dentro da pasta
    first, second = entries["nuvem/grande.jsonl"], entries["mestre.jsonl"]
    assert not first["complete"] and not second["complete"]
    assert abs(first["bytes"] - second["bytes"]) < 2_000
    # Não foi preciso baixar os arquivos grandes inteiros.
    assert summary["downloaded"] < 1_300_000 < len(files["mestre.jsonl"])

    # Cada arquivo foi pedido uma vez, e a lista veio em várias páginas.
    asked = [path for path, _ in server.downloads()]
    assert sorted(asked) == sorted(entries) and len(server.paths(prefix=f"/api/datasets/{REPO}/tree/")) > 3
    texts = texts_in(out)
    assert texts["nuvem__grande.jsonl"][0].startswith("Pergunta: Conversa número 0: ")
    assert "\n\nResposta: " in texts["mestre.jsonl"][0] and "perito" not in texts["nuvem__grande.jsonl"][0]
    assert not list(out.glob("*.tmp"))
    printed = capsys.readouterr().out
    assert "8 cópias repetidas" in printed and f"mrklaus prepare --input {out}" in printed
    # O que o conjunto tem em outros formatos não é lido, e a tela diz o quê.
    assert "mais 2 arquivo(s) de outros formatos, que a mr.klaus não lê: .gz 1, .md 1." in printed

    # O prepare lê a pasta como veio: um documento por registro, sem o arquivo de controle.
    meta = prepare_dataset([str(out)], tmp_path / "processado", vocab_size=400, verbose=False)
    assert meta["n_documents"] == summary["records"] == sum(entry["records"] for entry in entries.values())


def test_running_again_continues_and_a_larger_budget_tops_up(serve, tmp_path):
    server = serve(sample_files())
    out = tmp_path / "c"
    first = fetch_dataset(REPO, out_dir=out, max_mb=0.5, ask_token=never_ask, verbose=False)
    before = texts_in(out)
    asked = len(server.downloads())

    # Mesmo pedido: nada é baixado de novo e nada muda.
    again = fetch_dataset(REPO, out_dir=out, max_mb=0.5, ask_token=never_ask, verbose=False)
    assert len(server.downloads()) == asked and again["bytes"] == first["bytes"] and texts_in(out) == before

    # Pedido maior: só os arquivos que tinham sido cortados são lidos de novo, e crescem.
    more = fetch_dataset(REPO, out_dir=out, max_mb=1.2, ask_token=never_ask, verbose=False)
    assert sorted(path for path, _ in server.downloads()[asked:]) == ["mestre.jsonl", "nuvem/grande.jsonl"]
    assert 1_160_000 < more["bytes"] < 1_202_000
    after = texts_in(out)
    assert all(after[name][: len(texts)] == texts for name, texts in before.items())
    assert len(after["mestre.jsonl"]) > 2 * len(before["mestre.jsonl"])

    # Um arquivo apagado à mão volta; os outros ficam como estão.
    (out / "mestre.jsonl").unlink()
    asked = len(server.downloads())
    fetch_dataset(REPO, out_dir=out, max_mb=1.2, ask_token=never_ask, verbose=False)
    assert [path for path, _ in server.downloads()[asked:]] == ["mestre.jsonl"]
    assert texts_in(out)["nuvem__grande.jsonl"] == after["nuvem__grande.jsonl"]

    # Pedir mais do que o conjunto tem traz tudo e avisa, sem erro.
    everything = fetch_dataset(REPO, out_dir=out, max_mb=50, ask_token=never_ask, verbose=False)
    entries = json.loads((out / MANIFEST).read_text(encoding="utf-8"))["files"]
    assert all(entry["complete"] for entry in entries.values())
    assert len(texts_in(out)["mestre.jsonl"]) == 4000 and everything["bytes"] < 50e6
    asked = len(server.downloads())
    fetch_dataset(REPO, out_dir=out, max_mb=50, ask_token=never_ask, verbose=False)
    assert len(server.downloads()) == asked


def test_large_line_files_are_sampled_from_start_to_end(serve, tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "_MIN_SPAN_FILE", 200_000)
    monkeypatch.setattr(hub, "_SPAN_BYTES", 100_000)
    monkeypatch.setattr(hub, "_MIN_SPAN_TEXT", 10_000)
    rng = random.Random(1)
    records = [qa(index, rng, 80) for index in range(3000)]
    files = {"linhas.jsonl": as_lines(records), "lista.json": as_list(records), "indentado.jsonl": as_list(records)}

    def positions(name):
        return [int(text.split(":")[1].split()[-1]) for text in texts_in(tmp_path / name)[f"{name}.jsonl"]]

    server = serve(files, big=list(files))
    fetch_dataset(REPO, out_dir=tmp_path / "linhas", max_mb=0.24, include=["linhas.jsonl"], verbose=False)
    ranges = [wanted for _, wanted in server.downloads()]
    assert len(ranges) == 8 and all(wanted and wanted.startswith("bytes=") for wanted in ranges)
    found = positions("linhas")
    assert found == sorted(found) and len(set(found)) == len(found)
    # Oito trechos do mesmo tamanho, espalhados pelo arquivo inteiro.
    assert [min(found) < 10] + [any(start <= n < start + 375 for n in found) for start in range(0, 3000, 375)] == [True] * 9
    assert max(found) > 2600 and len(found) < 600

    # Lista JSON e JSONL indentado não têm um registro por linha: só o começo é lido.
    for name in ("lista", "indentado"):
        fetch_dataset(REPO, out_dir=tmp_path / name, max_mb=0.24, include=[f"{name}.json*"], verbose=False)
        found = positions(name)
        assert found == list(range(len(found))) and 300 < len(found) < 600

    # Servidor que ignora o pedido de trecho, ou que o recusa com erro: volta a ler só do
    # começo, e nada vem repetido.
    for behaviour in (False, "refuse"):
        serve(files, big=list(files), ranges=behaviour)
        out = tmp_path / f"semtrecho_{behaviour}"
        summary = fetch_dataset(REPO, out_dir=out, max_mb=0.24, include=["linhas.jsonl"], verbose=False)
        found = [int(text.split(":")[1].split()[-1]) for text in texts_in(out)["linhas.jsonl"]]
        assert found == list(range(len(found))) and 200_000 < summary["bytes"] < 242_000
        assert summary["duplicates"] == 0 and summary["failed"] == []


# --------------------------------------------------------------------------- login


def test_gated_dataset_asks_for_the_token_and_keeps_it_safe(serve, tmp_path, capsys):
    files = sample_files(small=3, big_records=400)
    server = serve(files, gated="auto", big=["mestre.jsonl"], accounts={TOKEN: ("luiz", True)})
    asked = []

    def ask(instructions):
        asked.append(instructions)
        return TOKEN

    out = tmp_path / "c"
    summary = fetch_dataset(REPO, out_dir=out, max_mb=0.1, ask_token=ask, save_token=True)
    assert summary["bytes"] > 60_000 and len(asked) == 1
    assert "aceite as condições" in asked[0] and "/settings/tokens" in asked[0] and f"/datasets/{REPO}" in asked[0]

    # O token foi para o Hugging Face, e não para o servidor dos arquivos grandes.
    downloads = [headers for name, path, headers in server.requests if name == "hub" and "/resolve/" in path]
    assert downloads and all(headers.get("Authorization") == f"Bearer {TOKEN}" for headers in downloads)
    cdn = [headers for name, _, headers in server.requests if name == "cdn"]
    assert cdn and all("Authorization" not in headers for headers in cdn)
    # Os arquivos pequenos são redirecionados dentro do próprio Hugging Face: ali o token segue junto.
    inside = [headers for name, path, headers in server.requests if name == "hub" and "/resolve-cache/" in path]
    assert inside and all(headers.get("Authorization") == f"Bearer {TOKEN}" for headers in inside)

    # Fica guardado onde só o dono lê, e não aparece na tela nem nos arquivos baixados.
    saved = tmp_path / "hf" / "token"
    assert saved.read_text() == TOKEN and stat.S_IMODE(saved.stat().st_mode) == 0o600
    printed = capsys.readouterr()
    assert TOKEN not in printed.out + printed.err and "Token aceito (conta luiz)" in printed.out
    assert all(TOKEN not in path.read_text(encoding="utf-8") for path in out.iterdir())

    # Da segunda vez o token guardado basta.
    fetch_dataset(REPO, out_dir=tmp_path / "outra", max_mb=0.1, ask_token=never_ask, verbose=False)
    assert (tmp_path / "outra" / MANIFEST).exists()


def test_refused_logins_are_explained(serve, tmp_path):
    files = sample_files(small=2, big_records=50)
    serve(files, gated="manual", accounts={TOKEN: ("luiz", False)})
    out = tmp_path / "c"

    # Sem terminal para perguntar: explica o que fazer, e não deixa nada pela metade.
    with pytest.raises(HubError) as failure:
        fetch_dataset(REPO, out_dir=out, ask_token=lambda instructions: "", verbose=False)
    message = str(failure.value)
    assert "pede login" in message and "/join" in message and "Não escreva o token no próprio comando" in message
    assert not out.exists()

    # Token errado: pergunta de novo, até três vezes.
    answers = []

    def wrong(instructions):
        answers.append(instructions)
        return "token-errado"

    with pytest.raises(HubError, match="não aceitou o token"):
        fetch_dataset(REPO, out_dir=out, ask_token=wrong, save_token=True, verbose=False)
    assert len(answers) == 3 and "não aceitou o token" in answers[1]
    assert not (tmp_path / "hf" / "token").exists()

    # Token certo, condições não aceitas: diz onde aceitar, e que o autor aprova à mão.
    with pytest.raises(HubError) as failure:
        fetch_dataset(REPO, out_dir=out, token=TOKEN, ask_token=never_ask, verbose=False)
    message = str(failure.value)
    assert failure.value.status == 403 and "não liberou este conjunto" in message
    assert f"/datasets/{REPO}" in message and "o autor aprova" in message and "not in the authorized list" in message
    assert TOKEN not in message and not list(out.glob("*.jsonl"))

    # Um token guardado que deixou de valer é trocado por um novo.
    hub.store_token("token-antigo")
    with pytest.raises(HubError, match="não liberou este conjunto"):
        fetch_dataset(REPO, out_dir=out, ask_token=lambda instructions: TOKEN, save_token=False, verbose=False)


def test_denied_access_waits_for_the_person_to_fix_it(serve, tmp_path):
    files = sample_files(small=2, big_records=50)
    other = "token-da-outra-conta"
    server = serve(files, gated="auto", accounts={TOKEN: ("luiz", False), other: ("ana", True)})
    shown = []

    # A pessoa aceita as condições na página e aperta Enter: o download segue, sem rodar tudo de novo.
    def accepts_and_presses_enter(message):
        shown.append(message)
        server.accounts[TOKEN] = ("luiz", True)
        return ""

    summary = fetch_dataset(
        REPO, out_dir=tmp_path / "a", max_mb=0.05, token=TOKEN, ask_token=never_ask,
        ask_retry=accepts_and_presses_enter, verbose=False,
    )
    assert summary["bytes"] > 20_000 and len(shown) == 1
    assert "não liberou este conjunto para a conta (luiz)" in shown[0] and "aceite as condições" in shown[0]
    assert "rode o mesmo comando" not in shown[0]  # o comando está esperando: não é para rodar de novo
    assert TOKEN not in shown[0]

    # Ou cola o token de outra conta, que já tem acesso: ele é conferido, guardado e usado.
    server.accounts[TOKEN] = ("luiz", False)
    hub.store_token(TOKEN)
    summary = fetch_dataset(
        REPO, out_dir=tmp_path / "b", max_mb=0.05, ask_token=never_ask,
        ask_retry=lambda message: other, save_token=True, verbose=False,
    )
    assert summary["bytes"] > 20_000 and hub.stored_token() == other

    # Um token novo que não vale cai no pedido de token de sempre.
    hub.store_token(TOKEN)
    asked = []

    def ask(instructions):
        asked.append(instructions)
        return other

    fetch_dataset(
        REPO, out_dir=tmp_path / "c", max_mb=0.05, ask_token=ask,
        ask_retry=lambda message: "token-digitado-errado", save_token=False, verbose=False,
    )
    assert len(asked) == 1 and "não aceitou o token" in asked[0]

    # Enter sem ter resolvido: pergunta mais algumas vezes e então para, com a explicação.
    retries = []
    with pytest.raises(HubError, match="não liberou este conjunto") as failure:
        fetch_dataset(
            REPO, out_dir=tmp_path / "d", max_mb=0.05, token=TOKEN, ask_token=never_ask,
            ask_retry=lambda message: retries.append(message) or "", verbose=False,
        )
    assert len(retries) == 5 and "rode o mesmo comando de novo" in str(failure.value)
    assert not list((tmp_path / "d").glob("*.jsonl"))


def test_public_dataset_needs_no_login_and_the_environment_token_is_used(serve, tmp_path, monkeypatch):
    files = sample_files(small=2, big_records=50)
    server = serve(files, accounts={TOKEN: ("luiz", True)})
    fetch_dataset(REPO, out_dir=tmp_path / "a", max_mb=0.05, ask_token=never_ask, verbose=False)
    assert all("Authorization" not in headers for _, _, headers in server.requests)
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    fetch_dataset(REPO, out_dir=tmp_path / "b", max_mb=0.05, ask_token=never_ask, verbose=False)
    assert server.requests[-1][2].get("Authorization") == f"Bearer {TOKEN}"
    # Por conexão sem cifra o token só vai para um servidor nesta mesma máquina.
    assert hub.Hub("http://exemplo.com", token=TOKEN)._may_send_token("http://exemplo.com/api") is False
    assert hub.Hub("https://huggingface.co", token=TOKEN)._may_send_token("https://huggingface.co/api") is True
    assert hub.Hub("https://huggingface.co", token=TOKEN)._may_send_token("https://cdn.exemplo.com/x") is False
    assert hub.Hub("https://huggingface.co", token=TOKEN)._may_send_token("http://huggingface.co/api") is False


# -------------------------------------------------------------------------- falhas


def test_dropped_connections_are_retried_and_then_reported(serve, tmp_path, capsys):
    files = sample_files(small=3, big_records=300)
    server = serve(files)
    server.drop["mestre.jsonl"] = 2  # cai duas vezes, na terceira vai
    server.rate_limited = 1  # e o servidor pede uma pausa no primeiro arquivo
    out = tmp_path / "c"
    summary = fetch_dataset(REPO, out_dir=out, max_mb=5, ask_token=never_ask)
    assert summary["failed"] == [] and len(texts_in(out)["mestre.jsonl"]) == 300
    assert "pediu uma pausa" in capsys.readouterr().err

    # Um arquivo que não vem de jeito nenhum não impede os outros, e fica para a próxima vez.
    server.drop["nuvem/grande.jsonl"] = 99
    other = tmp_path / "d"
    summary = fetch_dataset(REPO, out_dir=other, max_mb=5, ask_token=never_ask)
    assert summary["failed"] == ["nuvem/grande.jsonl"] and "falharam no download" in capsys.readouterr().out
    assert "nuvem/grande.jsonl" not in json.loads((other / MANIFEST).read_text())["files"]
    assert not list(other.glob("*.tmp")) and len(texts_in(other)["mestre.jsonl"]) == 300
    server.drop.clear()
    summary = fetch_dataset(REPO, out_dir=other, max_mb=5, ask_token=never_ask, verbose=False)
    assert summary["failed"] == [] and len(texts_in(other)["nuvem__grande.jsonl"]) == 300

    # Sem servidor nenhum: mensagem de rede, não um traceback.
    server.__exit__()
    with pytest.raises(HubError, match="Não consegui falar com"):
        fetch_dataset(REPO, out_dir=tmp_path / "e", verbose=False)


def test_repeated_records_and_unknown_formats(serve, tmp_path, capsys):
    rng = random.Random(4)
    records = [qa(index, rng) for index in range(40)]
    files = {
        "a.jsonl": as_lines(records),
        "b.jsonl": as_lines(records[20:] + [qa(index, rng) for index in range(100, 110)]),
        "tabela.json": as_list([{"id": index, "nota": 7.5, "sigla": "XSS"} for index in range(30)]),
        "quebrado.json": b'[{"text": "um registro bom, antes do defeito"}, {"text": sem aspas}, {"text": "outro bom"}]',
        # Registros só de campos curtos, como os "real-examples" do conjunto de cibersegurança.
        "casos.json": as_list(
            [{"incident": f"Invasão da ponte número {index}", "year": 2020 + index, "category": "blockchain"} for index in range(6)]
        ),
        "guias.json": as_list(
            [{"id": "g1", "system": "Ubuntu Server", "hardening_steps": ["Desligar o login do root", "Ligar o firewall"]}]
        ),
    }
    serve(files)
    out = tmp_path / "c"
    summary = fetch_dataset(REPO, out_dir=out, max_mb=5, ask_token=never_ask)
    texts = texts_in(out)
    # O arquivo menor é lido primeiro; do maior entram só os registros que ainda não tinham vindo.
    assert len(texts["b.jsonl"]) == 30 and len(texts["a.jsonl"]) == 20 and summary["duplicates"] == 20
    assert len(set(texts["a.jsonl"]) | set(texts["b.jsonl"])) == 50
    assert texts["quebrado.jsonl"] == ["um registro bom, antes do defeito", "outro bom"]
    assert "tabela.jsonl" not in texts
    # Os registros de campos curtos viram fichas, uma por registro.
    assert len(texts["casos.jsonl"]) == 6 and texts["casos.jsonl"][2] == "incident: Invasão da ponte número 2\nyear: 2022\ncategory: blockchain"
    assert texts["guias.jsonl"] == ["system: Ubuntu Server\nhardening steps:\n- Desligar o login do root\n- Ligar o firewall"]
    printed = capsys.readouterr().out
    assert "ficaram de fora: 20." in printed and "foram pulados: 1." in printed
    assert "tabela.json (campos: id, nota, sigla)" in printed and "rendeu menos texto" in printed
    assert "1 arquivo(s) não tinham registros" in printed and "casos.json" not in printed
    # Rodar de novo não repete o download do arquivo que não rendeu nada.
    entries = json.loads((out / MANIFEST).read_text(encoding="utf-8"))["files"]
    assert entries["tabela.json"] == {"out": "tabela.jsonl", "bytes": 0, "records": 0, "complete": True}

    # Um conjunto do qual não sai texto nenhum é um erro (a fila "fetch && prepare" para aqui),
    # e a tela mostra os campos que os registros tinham. Da segunda vez, o mesmo erro, sem baixar de novo.
    server = serve({"tabela.json": files["tabela.json"], "notas.jsonl": as_lines([{"id": 1, "nota": 2.5}])})
    empty = tmp_path / "vazio"
    for expected_downloads in (2, 2):
        with pytest.raises(HubError, match="não renderam nenhum texto"):
            fetch_dataset(REPO, out_dir=empty, max_mb=5, ask_token=never_ask)
        assert len(server.downloads()) == expected_downloads
    assert "tabela.json (campos: id, nota, sigla)" in capsys.readouterr().out
    assert not list(empty.glob("*.jsonl"))


def test_a_newer_converter_reads_again_what_gave_nothing(serve, tmp_path):
    rng = random.Random(6)
    cases = [{"incident": f"Invasão da ponte número {index}", "year": 2020 + index, "category": "blockchain"} for index in range(6)]
    files = {
        "a.jsonl": as_lines([qa(index, rng) for index in range(20)]),
        "casos.json": as_list(cases),
        "tabela.json": as_list([{"id": index, "nota": 7.5, "sigla": "XSS"} for index in range(30)]),
    }
    server = serve(files)
    out = tmp_path / "c"
    fetch_dataset(REPO, out_dir=out, max_mb=5, ask_token=never_ask, verbose=False)
    manifest = json.loads((out / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["converter"] == hub.CONVERTER and manifest["files"]["casos.json"]["records"] == 6

    # A pasta como a versão 0.1.2 a deixava: o arquivo de fichas marcado como lido, sem render nada.
    del manifest["converter"]
    manifest["files"]["casos.json"] = {"out": "casos.jsonl", "bytes": 0, "records": 0, "complete": True}
    (out / "casos.jsonl").unlink()
    (out / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    asked = len(server.downloads())
    kept = (out / "a.jsonl").read_bytes()
    fetch_dataset(REPO, out_dir=out, max_mb=5, ask_token=never_ask, verbose=False)
    again = sorted(path for path, _ in server.downloads()[asked:])
    assert again == ["casos.json", "tabela.json"] and len(texts_in(out)["casos.jsonl"]) == 6
    assert (out / "a.jsonl").read_bytes() == kept  # o que já tinha rendido texto fica como está

    # Com o conversor atual anotado, o que não rende nada não é pedido outra vez.
    asked = len(server.downloads())
    fetch_dataset(REPO, out_dir=out, max_mb=5, ask_token=never_ask, verbose=False)
    assert len(server.downloads()) == asked


def test_wrong_requests_are_explained(serve, tmp_path, capsys):
    files = sample_files(small=2, big_records=50)
    server = serve(files)
    out = tmp_path / "c"
    with pytest.raises(HubError, match="Não achei o conjunto dona/outro"):
        fetch_dataset("dona/outro", out_dir=out, ask_token=lambda instructions: "", verbose=False)
    with pytest.raises(HubError, match="revisão v9"):
        fetch_dataset(REPO, out_dir=out, revision="v9", verbose=False)
    with pytest.raises(HubError, match="com esse filtro"):
        fetch_dataset(REPO, out_dir=out, include=["pasta-que-nao-existe"], verbose=False)
    with pytest.raises(ValueError, match="maior que zero"):
        fetch_dataset(REPO, out_dir=out, max_mb=0, verbose=False)
    assert not out.exists() and server.downloads() == []

    # Uma pasta guarda um conjunto só.
    fetch_dataset(REPO, out_dir=out, max_mb=0.05, verbose=False)
    (out / MANIFEST).write_text(json.dumps({"repo": "outra/coisa", "revision": "main", "files": {}}), encoding="utf-8")
    with pytest.raises(HubError, match="já guarda outro conjunto"):
        fetch_dataset(REPO, out_dir=out, max_mb=0.05, verbose=False)

    # --list mostra o que há, sem baixar nem criar pasta.
    asked = len(server.downloads())
    capsys.readouterr()
    assert cli.main(["fetch", REPO, "--list", "--out", str(tmp_path / "lista")]) == 0
    printed = capsys.readouterr().out
    assert "redes" in printed and "(raiz)" in printed and "cópias repetidas" in printed
    assert "2 outros formatos (.gz 1, .md 1)" in printed
    assert len(server.downloads()) == asked and not (tmp_path / "lista").exists()


def test_command_line(serve, tmp_path, capsys, monkeypatch):
    server = serve(sample_files(small=2, big_records=50))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["fetch", f"{server.url}/datasets/{REPO}", "--max-mb", "0.05", "--exclude", "mestre.jsonl"]) == 0
    assert (tmp_path / "conjuntos" / "dona__conjunto" / MANIFEST).exists()  # a pasta padrão leva o nome do conjunto
    assert "mestre.jsonl" not in os.listdir(tmp_path / "conjuntos" / "dona__conjunto")
    assert not (tmp_path / "dados").exists()  # os textos de quem usa ficam separados do que foi baixado
    capsys.readouterr()

    # Endereço de modelo, e não de conjunto de dados: erro explicado, código 1.
    assert cli.main(["fetch", "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct"]) == 1
    assert "não é de um conjunto de dados" in capsys.readouterr().err

    # Ctrl+C no meio: código 130, para a fila "fetch && prepare && train" parar.
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(hub._Fetcher, "take", interrupted)
    assert cli.main(["fetch", REPO, "--out", "outra", "--max-mb", "0.05"]) == 130
    assert "rode o mesmo comando para continuar" in capsys.readouterr().err
