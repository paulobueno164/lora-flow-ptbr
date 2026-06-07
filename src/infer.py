"""Inferência rápida: instrução em PT-BR -> JSON de automação.

Uso:
    python src/infer.py --adapter outputs/adapter "Todo dia às 9h, envie um email para joao@empresa.com com assunto \"Bom dia\""
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_MODEL, build_messages


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("instruction", help="pedido em português")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    text = tokenizer.apply_chat_template(
        build_messages(args.instruction), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    gen = out[0][inputs["input_ids"].shape[1]:]
    print(tokenizer.decode(gen, skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
