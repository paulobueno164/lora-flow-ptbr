"""Gera o dataset sintético (PT-BR -> JSON de automação).

Saída: data/train.jsonl, data/val.jsonl, data/test.jsonl e data/schema.json.
Cada linha: {"instruction": "...", "output": "<json canônico>"}.

O dataset é determinístico (seed fixa) e os splits não compartilham instruções
(dedup por string), evitando vazamento treino/teste.
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import SCHEMA, canonical_json  # noqa: E402

HERE = os.path.dirname(__file__)
SEED = 42

# --- Frases de gatilho ---------------------------------------------------------
TRIGGER_PHRASES = {
    "webhook": [
        "Quando o sistema receber um webhook",
        "Ao receber uma chamada de API",
        "Quando chegar um webhook",
        "Assim que um webhook for disparado",
        "Toda vez que um webhook entrar",
    ],
    "formulario": [
        "Quando alguém preencher o formulário",
        "Ao receber um novo formulário",
        "Quando um formulário for enviado",
        "Sempre que um lead preencher o formulário",
        "Assim que chegar uma resposta do formulário",
    ],
    "agendamento": [
        "Todo dia às 9h",
        "Toda segunda-feira de manhã",
        "A cada hora",
        "Todo fim de mês",
        "Uma vez por dia",
    ],
}

# --- Pools de valores ----------------------------------------------------------
NAMES = ["João", "Maria", "Ana", "Carlos", "Bruno", "Paula", "Lucas", "Marina",
         "Pedro", "Júlia", "Rafael", "Camila", "o cliente", "o lead", "o gerente"]
EMAILS = ["joao@empresa.com", "suporte@loja.com", "vendas@acme.com", "ana@teste.com",
          "contato@site.com", "rh@firma.com", "financeiro@empresa.com"]
SUBJECTS = ["Boas-vindas", "Confirmação de pedido", "Novo lead", "Fatura em aberto",
            "Obrigado pelo contato", "Atualização do seu pedido", "Lembrete de reunião"]
MESSAGES = ["seu pedido foi confirmado", "obrigado pelo contato", "sua entrega está a caminho",
            "bem-vindo", "falta pouco para concluir", "temos uma novidade para você"]
SHEETS = ["Leads", "Vendas", "Clientes", "Pedidos", "Financeiro", "Contatos"]
APPS = ["trello", "asana", "pipedrive"]
TITLES = ["Ligar para o cliente", "Enviar proposta", "Revisar contrato",
          "Agendar reunião", "Fazer follow-up", "Atualizar cadastro"]
METHODS = ["GET", "POST"]
URLS = ["https://api.empresa.com/notify", "https://hooks.site.com/in",
        "https://crm.acme.com/sync", "https://api.loja.com/pedido"]


def make_action(rng: random.Random) -> tuple[str, str, dict]:
    """Retorna (frase_em_pt, action, params)."""
    action = rng.choice(["send_email", "send_whatsapp", "append_sheet",
                         "create_task", "http_request"])
    if action == "send_email":
        to, subject = rng.choice(EMAILS), rng.choice(SUBJECTS)
        phrase = f"envie um email para {to} com assunto \"{subject}\""
        return phrase, action, {"to": to, "subject": subject}
    if action == "send_whatsapp":
        to, msg = rng.choice(NAMES), rng.choice(MESSAGES)
        phrase = f"mande um WhatsApp para {to} dizendo \"{msg}\""
        return phrase, action, {"to": to, "message": msg}
    if action == "append_sheet":
        sheet = rng.choice(SHEETS)
        phrase = f"adicione uma linha na planilha \"{sheet}\""
        return phrase, action, {"sheet": sheet}
    if action == "create_task":
        app, title = rng.choice(APPS), rng.choice(TITLES)
        phrase = f"crie uma tarefa no {app} chamada \"{title}\""
        return phrase, action, {"app": app, "title": title}
    method, url = rng.choice(METHODS), rng.choice(URLS)
    phrase = f"faça uma requisição {method} para {url}"
    return phrase, action, {"method": method, "url": url}


def make_example(rng: random.Random) -> dict:
    trigger = rng.choice(list(TRIGGER_PHRASES))
    trigger_phrase = rng.choice(TRIGGER_PHRASES[trigger])
    action_phrase, action, params = make_action(rng)
    instruction = f"{trigger_phrase}, {action_phrase}."
    output = canonical_json({"trigger": trigger, "action": action, "params": params})
    return {"instruction": instruction, "output": output}


def main() -> None:
    rng = random.Random(SEED)
    seen: set[str] = set()
    examples: list[dict] = []
    # Gera até alcançar o total desejado de instruções únicas.
    target_total = 800
    attempts = 0
    while len(examples) < target_total and attempts < target_total * 50:
        attempts += 1
        ex = make_example(rng)
        if ex["instruction"] in seen:
            continue
        seen.add(ex["instruction"])
        examples.append(ex)

    rng.shuffle(examples)
    n_test, n_val = 100, 100
    test = examples[:n_test]
    val = examples[n_test:n_test + n_val]
    train = examples[n_test + n_val:]

    for name, rows in [("train", train), ("val", val), ("test", test)]:
        path = os.path.join(HERE, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} exemplos -> {path}")

    with open(os.path.join(HERE, "schema.json"), "w", encoding="utf-8") as fh:
        json.dump(SCHEMA, fh, ensure_ascii=False, indent=2)
    print("schema.json gerado")


if __name__ == "__main__":
    main()
