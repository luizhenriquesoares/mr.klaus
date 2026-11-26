import json
import random

import numpy as np
import pytest

from mrklaus.data import TokenDataset, pick_start_ids, prepare_dataset
from mrklaus.readers import collect_files, iter_documents, iter_text
from mrklaus.records import (
    ANSWER_LABEL,
    QUESTION_LABEL,
    JsonObjectScanner,
    describe_keys,
    format_question,
    iter_file_texts,
    iter_texts,
)
from mrklaus.tokenizer import BPETokenizer

from conftest import WORDS, make_text

RECORDS = [
    {"n": index, "texto": 'aspas " chaves { } barra \\ ' + "é" * index, "dentro": {"lista": [1, {"z": "}"}]}}
    for index in range(12)
]


def scan(data, size=None, **options):
    scanner = JsonObjectScanner(**options)
    chunks = [data] if size is None else [data[i : i + size] for i in range(0, len(data), size)]
    return list(scanner.scan(chunks)), scanner


# ------------------------------------------------------------------ achar registros


@pytest.mark.parametrize("size", [None, 1, 2, 3, 7, 64, 4096])
def test_scanner_reads_every_common_layout(size):
    as_lines = "\n".join(json.dumps(record, ensure_ascii=False) for record in RECORDS).encode()
    as_list = json.dumps(RECORDS, ensure_ascii=False).encode()
    indented = json.dumps(RECORDS, indent=2).encode()
    glued = "".join(json.dumps(record) for record in RECORDS).encode()
    with_bom = b"\xef\xbb\xbf" + as_lines.replace(b"\n", b"\r\n")
    for data in (as_lines, as_list, indented, glued, with_bom):
        found, scanner = scan(data, size)
        assert found == RECORDS
        assert scanner.invalid == 0 and scanner.objects == len(RECORDS)
    # Só o arquivo indentado tem registros que ocupam mais de uma linha.
    assert scan(as_lines, size)[1].multiline == 0
    assert scan(indented, size)[1].multiline == len(RECORDS)


def test_scanner_matches_json_on_random_documents():
    rng = random.Random(3)
    leaves = ["", "a{b", '"', "\\", "}\n{", "é ç", "\\\"", "😀", 1, 2.5, None, True, "x" * 40]

    def value(depth=0):
        kind = rng.random()
        if depth > 3 or kind < 0.3:
            return rng.choice(leaves)
        if kind < 0.6:
            return [value(depth + 1) for _ in range(rng.randint(0, 4))]
        return {rng.choice(["a", "b{", 'c"', "d\\"]) + str(i): value(depth + 1) for i in range(rng.randint(0, 4))}

    for _ in range(300):
        records = [{"i": i, "v": value()} for i in range(rng.randint(1, 6))]
        layout = rng.choice(["lines", "list", "indent", "ascii"])
        if layout == "lines":
            data = "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        elif layout == "ascii":
            data = "\n".join(json.dumps(record) for record in records)
        else:
            data = json.dumps(records, ensure_ascii=False, indent=2 if layout == "indent" else None)
        found, scanner = scan(data.encode(), rng.choice([None, 1, 2, 5, 17]))
        assert found == records and scanner.invalid == 0


def test_scanner_keeps_what_arrived_whole_from_a_cut_download():
    data = "\n".join(json.dumps(record) for record in RECORDS).encode()
    found, _ = scan(data[: len(data) - 15], 50)
    assert found == RECORDS[:-1]
    # Um trecho que começa no meio de um registro só perde esse registro.
    found, _ = scan(data[data.index(b"\n", 20) + 1 :], 50)
    assert found == RECORDS[1:]


def test_scanner_skips_invalid_pieces_and_recovers():
    lines = [json.dumps(record, ensure_ascii=False) for record in RECORDS]
    lines[3] = lines[3].replace('"texto": "', '"texto": "" ', 1)  # uma aspa a mais
    lines[7] = '{"n": 7, "texto": sem aspas}'
    found, scanner = scan("\n".join(lines).encode())
    assert [record["n"] for record in found] == [0, 1, 2, 4, 5, 6, 8, 9, 10, 11]
    assert scanner.invalid >= 2
    # Quebra de linha crua dentro de uma string: inválido no JSON, mas comum. É aceita.
    found, scanner = scan(b'{"a": "linha 1\nlinha 2"}\n{"b": 1}')
    assert found == [{"a": "linha 1\nlinha 2"}, {"b": 1}]


def test_scanner_descends_into_a_wrapper_too_large_to_hold():
    wrapper = json.dumps({"info": {"versão": 1}, "dados": RECORDS, "fim": "x"}, ensure_ascii=False).encode()
    # Pequeno o bastante: chega inteiro, e a conversão em texto é que desce nele.
    found, _ = scan(wrapper, 50)
    assert len(found) == 1 and found[0]["dados"] == RECORDS
    # Grande demais: os registros de dentro saem um por um.
    for size in (1, 7, 50, 150):
        found, scanner = scan(wrapper + b"\n" + json.dumps(RECORDS[0]).encode(), size, max_object_bytes=200)
        assert [record for record in found if "n" in record] == RECORDS + [RECORDS[0]]
        assert scanner.invalid == 0
    # Aninhamento sem fim não trava a leitura nem estoura a memória.
    deep = b'{"a":' * 5000 + b'"x"' + b"}" * 5000 + b'\n{"depois": 1}'
    found, _ = scan(deep, 64, max_object_bytes=100)
    assert found[-1] == {"depois": 1}


def test_scanner_reads_records_stored_as_strings():
    data = "\n".join(json.dumps(json.dumps(record, ensure_ascii=False)) for record in RECORDS).encode()
    for size in (None, 1, 9):
        assert scan(data, size)[0] == RECORDS
    assert scan(b'"um texto qualquer" "outro {sem json" 12 [1, 2]')[0] == []


# ------------------------------------------------------------ registro -> texto


def one(record):
    texts = list(iter_texts(record))
    assert len(texts) == 1
    return texts[0]


def test_conversations_become_questions_and_answers():
    sharegpt = {
        "conversations": [
            {"from": "system", "value": "You are a cybersecurity expert."},
            {"from": "human", "value": "What is XSS?"},
            {"from": "gpt", "value": "## XSS\n\nIt injects scripts."},
            {"from": "human", "value": "And CSRF?"},
            {"from": "gpt", "value": "It forges requests."},
        ]
    }
    assert one(sharegpt) == (
        "Pergunta: What is XSS?\n\nResposta: ## XSS\n\nIt injects scripts.\n\n"
        "Pergunta: And CSRF?\n\nResposta: It forges requests."
    )
    openai = {
        "messages": [
            {"role": "system", "content": "Seja breve."},
            {"role": "user", "content": [{"type": "text", "text": "Oi?"}, {"type": "image_url", "image_url": {}}]},
            {"role": "tool", "content": "resultado interno"},
            {"role": "assistant", "content": "Olá."},
        ]
    }
    assert one(openai) == "Pergunta: Oi?\n\nResposta: Olá."
    # Conversa sem resposta não ensina nada: fica de fora, sem cair na leitura genérica.
    assert list(iter_texts({"messages": [{"role": "user", "content": "Tem alguém aí? " * 30}]})) == []


def test_instruction_records_in_their_many_spellings():
    alpaca = {"Instruction": "Explain SQL injection.", "Input": "", "Output": "It abuses queries.", "Metadata": {"domain": "web"}}
    assert one(alpaca) == "Pergunta: Explain SQL injection.\n\nResposta: It abuses queries."
    with_input = {"instruction": "Classify.", "input": "SELECT * FROM users", "output": "A query."}
    assert one(with_input) == "Pergunta: Classify.\n\nSELECT * FROM users\n\nResposta: A query."
    assert one({"question": " P? ", "answer": "R.\r\nFim\x00"}) == "Pergunta: P?\n\nResposta: R.\nFim"
    assert one({"prompt": "P", "completion": "R"}) == "Pergunta: P\n\nResposta: R"
    assert one({"system": "Você é um perito.", "user": "P", "assistant": "R"}) == "Pergunta: P\n\nResposta: R"
    assert one({"input": "P", "output": "R"}) == "Pergunta: P\n\nResposta: R"
    assert format_question("  What is XSS? ") + " ok" == f"{QUESTION_LABEL} What is XSS?\n\n{ANSWER_LABEL} ok"


def test_plain_text_and_unknown_formats():
    assert one({"text": "Um parágrafo."}) == "Um parágrafo."
    assert one({"title": "Capítulo 1", "content": "Era uma vez.", "id": 7}) == "Capítulo 1\n\nEra uma vez."
    long = "Uma frase comprida o bastante para parecer texto corrido de verdade. " * 4
    unknown = {
        "metadata": {"domain": "web-security", "source": "Uma fonte que não é texto de treino " * 5},
        "difficulty": "expert",
        "nome": "Referência sobre XSS",
        "partes": [long.strip(), {"corpo": long.strip() + " Fim.", "nota": 3}],
    }
    # O objeto de dentro vira um documento; o texto solto em volta dele, outro.
    assert list(iter_texts(unknown)) == [f"Referência sobre XSS\n\n{long.strip()}", f"{long.strip()} Fim."]
    del unknown["partes"][1]["nota"], unknown["partes"][1]["corpo"]
    assert one(unknown) == f"Referência sobre XSS\n\n{long.strip()}"
    sections = {"title": "Guia", "sections": [{"heading": "Parte A", "body": long}, {"rótulo": "B", "resumo": "curto"}]}
    assert list(iter_texts(sections)) == [f"Parte A\n\n{long.strip()}"]
    # Sem nenhum campo com cara de texto, o registro não vira documento.
    assert list(iter_texts({"a": "curto", "b": 3, "c": {"d": "também curto"}})) == []
    assert list(iter_texts({"metadata": {"descrição": long}})) == []
    assert describe_keys({"a": 1, "b": 2}) == "a, b"


def test_records_made_of_short_fields_become_cards():
    incident = {"incident": "Ronin Bridge hack", "fine": None, "year": 2022, "category": "blockchain-security", "id": 9}
    card = "incident: Ronin Bridge hack\nyear: 2022\ncategory: blockchain-security"
    assert one(incident) == card
    guide = {
        "id": "hard-001",
        "system": "Ubuntu Server 22.04",
        "hardening_steps": ["Disable root login over SSH", "Enable the firewall"],
        "verification_commands": ["sshd -T | grep permitrootlogin", "ufw status"],
        "category": "linux",
        "tags": ["ssh", "firewall"],
        "reviewed": True,
        "metadata": {"source": "um texto que não entra na ficha"},
    }
    assert one(guide) == (
        "system: Ubuntu Server 22.04\n"
        "hardening steps:\n- Disable root login over SSH\n- Enable the firewall\n"
        "verification commands:\n- sshd -T | grep permitrootlogin\n- ufw status\n"
        "category: linux\n"
        "tags: ssh, firewall"
    )
    # Um invólucro sem texto próprio rende uma ficha por registro; os objetos de dentro
    # de um registro entram na ficha dele.
    assert list(iter_texts({"versão": 2, "exemplos": [incident, [incident]]})) == [card, card]
    nested = {
        "caso": "Vazamento de dados de clientes",
        "detalhes": {"ano": 2019, "multa": "5 milhões", "nota": "linha um\nlinha dois"},
        "etapas": [{"passo": "Aviso aos clientes", "prazo": "72 horas", "url": "https://exemplo.com"}, {"id": 4}],
    }
    assert one(nested) == (
        "caso: Vazamento de dados de clientes\ndetalhes ano: 2019\ndetalhes multa: 5 milhões\n"
        "detalhes nota:\nlinha um\nlinha dois\netapas:\n- passo: Aviso aos clientes; prazo: 72 horas"
    )
    # Só siglas e números é linha de tabela, não texto de treino.
    assert list(iter_texts({"protocol": "tcp", "service": "http", "bytes": 181, "label": "normal"})) == []
    assert list(iter_texts({"incident": "Equifax", "year": 2017, "category": "data-breach"})) == []
    assert list(iter_texts({"name": "pacote", "version": "1.0", "deps": {"a": "^1"}})) == []
    # Um formato conhecido sem o que aproveitar continua de fora, sem virar ficha.
    unanswered = {"messages": [{"role": "user", "content": "Tem alguém aí?"}], "tema": "uma conversa sem resposta"}
    assert list(iter_texts(unanswered)) == []
    assert list(iter_texts({"registros": [unanswered], "nome": "um invólucro com nome"})) == []
    # Quem tem texto corrido continua saindo como antes, sem os rótulos dos campos.
    long = "Uma frase comprida o bastante para parecer texto corrido de verdade. " * 4
    assert one({"nome": "Guia de resposta", "corpo": long, "ano": 2024}) == f"Guia de resposta\n\n{long.strip()}"


def test_wrappers_lists_and_broken_unicode():
    wrapper = {"versão": 2, "exemplos": [{"question": "P1", "answer": "R1"}, [{"question": "P2", "answer": "R2"}]]}
    assert list(iter_texts(wrapper)) == ["Pergunta: P1\n\nResposta: R1", "Pergunta: P2\n\nResposta: R2"]
    assert list(iter_texts([{"text": "a"}, "solto", 3, {"text": "b"}])) == ["a", "b"]
    # Meio par de substitutos não tem como virar UTF-8: é trocado, para não derrubar o prepare.
    broken = one(json.loads('{"text": "emoji cortado \\ud83d aqui"}'))
    assert broken == "emoji cortado � aqui"
    broken.encode("utf-8")


# ---------------------------------------------------------------- do arquivo ao treino


def qa_records(count, seed=0):
    rng = random.Random(seed)

    def sentence(size):
        return " ".join(rng.choice(WORDS) for _ in range(size)).capitalize()

    return [
        {"instruction": sentence(8) + "?", "input": "", "output": sentence(20) + ".\n\n" + sentence(25) + "."}
        for _ in range(count)
    ]


def test_record_files_are_one_document_per_record(tmp_path):
    records = qa_records(120)
    folder = tmp_path / "dados"
    (folder / "conjunto").mkdir(parents=True)
    lines = folder / "conjunto" / "a.jsonl"
    lines.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records[:70]), encoding="utf-8")
    (folder / "conjunto" / "b.json").write_text(json.dumps({"dados": records[70:]}, indent=1), encoding="utf-8")
    (folder / "conjunto" / ".mrklaus-fetch.json").write_text('{"text": "isto é controle, não corpus"}', encoding="utf-8")
    (folder / "livro.txt").write_text(make_text(300, seed=5), encoding="utf-8")

    files = collect_files([str(folder)])
    assert [path.name for path in files] == ["a.jsonl", "b.json", "livro.txt"]
    texts = list(iter_file_texts(lines))
    assert len(texts) == 70 and texts[0].startswith("Pergunta: ") and "\n\nResposta: " in texts[0]
    assert list(iter_documents(lines)) == [(text, True) for text in texts]
    assert "".join(iter_text(lines)) == "".join(text + "\n" for text in texts)

    out = tmp_path / "processado"
    meta = prepare_dataset([str(folder)], out, vocab_size=400, val_fraction=0.0, verbose=False)
    tokenizer = BPETokenizer.load(out / "tokenizer.json")
    tokens = TokenDataset(out / "train.bin", meta["dtype"]).data
    # Um marcador de fim por registro, mais um pelo livro.
    assert meta["n_documents"] == 121 and int((tokens == tokenizer.eot_id).sum()) == 121
    first = tokens.tolist()[: tokens.tolist().index(tokenizer.eot_id)]
    assert tokenizer.decode(first) == texts[0]
    # Com muitos documentos curtos, a geração parte do começo de um documento novo.
    assert pick_start_ids(tokens, tokenizer) == [tokenizer.eot_id]


def test_a_few_long_documents_still_start_from_a_line_break(tmp_path):
    # 70 registros longos: o marcador de fim aparece menos de uma vez a cada 5 mil tokens.
    folder = tmp_path / "dados"
    folder.mkdir()
    records = [{"text": make_text(260, seed=index)} for index in range(70)]
    (folder / "longos.jsonl").write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    meta = prepare_dataset([str(folder)], tmp_path / "out", vocab_size=300, val_fraction=0.0, verbose=False)
    tokenizer = BPETokenizer.load(tmp_path / "out" / "tokenizer.json")
    tokens = TokenDataset(tmp_path / "out" / "train.bin", meta["dtype"]).data
    assert int((tokens == tokenizer.eot_id).sum()) == 70 < len(tokens) // 5000
    start = pick_start_ids(tokens, tokenizer)
    assert start != [tokenizer.eot_id] and "\n" in tokenizer.decode(start)


def test_files_without_records_are_reported_not_fatal(tmp_path, capsys):
    folder = tmp_path / "dados"
    folder.mkdir()
    (folder / "config.json").write_text('{"name": "pacote", "version": "1.0", "deps": {"a": "^1"}}', encoding="utf-8")
    (folder / "quebrado.jsonl").write_text('{"text": "sem fim', encoding="utf-8")
    (folder / "bom.jsonl").write_text(
        "\n".join(json.dumps(record) for record in qa_records(30)), encoding="utf-8"
    )
    meta = prepare_dataset([str(folder)], tmp_path / "out", vocab_size=300, verbose=True)
    printed = capsys.readouterr().out
    assert "config.json não tem registros" in printed and "quebrado.jsonl não tem registros" in printed
    assert meta["n_documents"] == 30
    assert sorted(name.rsplit("/", 1)[-1] for name in meta["skipped_files"]) == ["config.json", "quebrado.jsonl"]
    # Só arquivos sem registros: o erro diz que não há texto, em vez de montar um dataset vazio.
    (folder / "bom.jsonl").unlink()
    with pytest.raises(ValueError, match="texto de menos"):
        prepare_dataset([str(folder)], tmp_path / "vazio", vocab_size=300, verbose=False)
    assert np.fromfile(tmp_path / "out" / "train.bin", dtype=meta["dtype"]).size > 0
