"""Avaliação no conjunto de teste — métricas objetivas antes/depois do LoRA.

Métricas:
  - valid_json   : % de saídas que são JSON válido
  - trigger_acc  : % com o campo "trigger" correto
  - action_acc   : % com o campo "action" correto
  - params_acc   : % com "params" exatamente igual ao esperado
  - exact_match  : % com o objeto JSON inteiro igual ao esperado

Uso:
    python src/evaluate.py                         # modelo base (baseline)
    python src/evaluate.py --adapter outputs/adapter   # modelo com LoRA
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_MODEL, build_messages, canonical_json, extract_json

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--adapter", default=None, help="caminho do adaptador LoRA (opcional)")
    p.add_argument("--n", type=int, default=0, help="limita o nº de exemplos (0 = todos)")
    p.add_argument("--tag", default=None, help="rótulo para o arquivo de resultados")
    return p.parse_args()


def load_model(model_name: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate(tokenizer, model, instruction: str) -> str:
    text = tokenizer.apply_chat_template(
        build_messages(instruction), tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs, max_new_tokens=96, do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()
    test_path = os.path.join(ROOT, "data", "test.jsonl")
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8")]
    if args.n:
        rows = rows[: args.n]

    tokenizer, model = load_model(args.model, args.adapter)

    n = len(rows)
    valid = trigger_ok = action_ok = params_ok = exact = 0
    samples = []
    for i, row in enumerate(rows):
        raw = generate(tokenizer, model, row["instruction"])
        pred = extract_json(raw)
        gold = json.loads(row["output"])
        if pred is not None:
            valid += 1
            if pred.get("trigger") == gold.get("trigger"):
                trigger_ok += 1
            if pred.get("action") == gold.get("action"):
                action_ok += 1
            if pred.get("params") == gold.get("params"):
                params_ok += 1
            if canonical_json(pred) == canonical_json(gold):
                exact += 1
        if i < 5:
            samples.append({"instruction": row["instruction"], "gold": row["output"], "pred": raw})

    metrics = {
        "n": n,
        "valid_json": round(100 * valid / n, 1),
        "trigger_acc": round(100 * trigger_ok / n, 1),
        "action_acc": round(100 * action_ok / n, 1),
        "params_acc": round(100 * params_ok / n, 1),
        "exact_match": round(100 * exact / n, 1),
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nAmostras:")
    for s in samples:
        print(f"  IN : {s['instruction']}")
        print(f"  OUT: {s['pred']}")
        print(f"  GOLD: {s['gold']}\n")

    tag = args.tag or ("lora" if args.adapter else "base")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"metrics_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump({"metrics": metrics, "samples": samples}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
