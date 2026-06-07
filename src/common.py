"""Definições compartilhadas: schema, prompt e parsing.

Tarefa: converter um pedido em português (PT-BR) para um JSON de automação
estruturado — inspirado no formato de fluxos do projeto Automatite.
"""
from __future__ import annotations

import json
import re
from typing import Any

# Modelo base (família Qwen). Pode ser trocado por outro modelo instruct pequeno.
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TRIGGERS = ["webhook", "formulario", "agendamento"]

ACTIONS = ["send_email", "send_whatsapp", "append_sheet", "create_task", "http_request"]

SCHEMA = {
    "trigger": "webhook | formulario | agendamento",
    "action": "send_email | send_whatsapp | append_sheet | create_task | http_request",
    "params": "objeto com os parâmetros da ação",
}

SYSTEM_PROMPT = (
    "Você converte pedidos de automação em português para um único objeto JSON. "
    "Responda APENAS com o JSON, em uma linha, sem texto antes ou depois, sem markdown. "
    'Schema: {"trigger": "webhook|formulario|agendamento", '
    '"action": "send_email|send_whatsapp|append_sheet|create_task|http_request", '
    '"params": {...}}'
)


def build_messages(instruction: str, target: str | None = None) -> list[dict[str, str]]:
    """Monta a lista de mensagens no formato chat (system + user [+ assistant])."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def canonical_json(obj: dict[str, Any]) -> str:
    """Serialização canônica (chaves ordenadas, sem espaços) para comparação estável."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict[str, Any] | None:
    """Extrai o primeiro objeto JSON de uma string (tolerante a texto ao redor)."""
    if not text:
        return None
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None
