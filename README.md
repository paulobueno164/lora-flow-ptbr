# 🧪 LoRA Flow PT-BR — fine-tuning de LLM para JSON de automação

> Fine-tuning **LoRA (PEFT)** do `Qwen2.5-0.5B-Instruct` para converter pedidos em
> **português** num **JSON de automação** estruturado — com dataset, treino, avaliação e
> **benchmark real antes/depois**. Inspirado no formato de fluxos do projeto
> [Automatite](https://github.com/paulobueno164/automatite).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT_LoRA-5E35B1)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E)
![Qwen](https://img.shields.io/badge/Qwen2.5--0.5B-615CED)

**[Português](#-português) · [English](#-english)**

---

## 🇧🇷 Português

### Resultado (antes vs. depois)

Avaliação em **100 exemplos de teste** (sem sobreposição com o treino), decodificação gulosa.
Modelo base: `Qwen/Qwen2.5-0.5B-Instruct`. Treinado **localmente numa RTX 3050 (4 GB)**.

| Métrica | Base (zero-shot) | **+ LoRA** |
| --- | ---: | ---: |
| JSON válido | 99% | **100%** |
| Acurácia do `trigger` | 56% | **100%** |
| Acurácia da `action` | 77% | **100%** |
| Acurácia dos `params` | 0% | **100%** |
| **Exact match (JSON inteiro)** | **0%** | **100%** |

O modelo base **entende** o pedido (acerta a ação 77% das vezes), mas **não respeita o
contrato de saída**: inventa nomes de ação, erra as chaves de `params`, envolve em markdown e
às vezes alucina valores. Treinando apenas **8,8M de parâmetros LoRA (~1,6% do modelo)**, a
saída passa a seguir o schema exatamente. Detalhes e amostras em
[`results/metrics.md`](results/metrics.md).

> ℹ️ O dataset é **sintético e de domínio fechado** (5 ações, 3 gatilhos), então o teto de
> 100% reflete o modelo aprendendo plenamente o formato. O objetivo é demonstrar o **pipeline
> de fine-tuning e o ganho mensurável**, não saturar um benchmark.

### A tarefa

Entrada (PT-BR) → saída (JSON em uma linha):

```
"Todo dia às 9h, envie um email para joao@empresa.com com assunto \"Bom dia\"."
→ {"action":"send_email","params":{"subject":"Bom dia","to":"joao@empresa.com"},"trigger":"agendamento"}
```

Schema: `trigger` ∈ {webhook, formulario, agendamento} · `action` ∈ {send_email,
send_whatsapp, append_sheet, create_task, http_request} · `params` específico de cada ação.

### Como funciona

- **Dataset sintético** (`data/generate_dataset.py`): 800 exemplos determinísticos
  (600 treino / 100 val / 100 teste), com **dedup entre splits** para evitar vazamento.
- **Treino** (`src/train_lora.py`): LoRA via PEFT (r=16, alvos em todas as projeções
  attn+MLP), **perda só na resposta** (prompt mascarado), `bf16`, **gradient checkpointing**
  para caber em 4 GB. Modelo base congelado.
- **Avaliação** (`src/evaluate.py`): métricas objetivas (JSON válido, acurácia por campo,
  exact match) comparando base vs. adaptador.
- **Adaptador treinado** versionado em [`adapter/`](adapter/) (35 MB) — o repo já vem pronto
  para inferência.

### Como reproduzir

```bash
# 1. PyTorch conforme sua CUDA (ex.: cu124) — veja requirements.txt
pip install -r requirements.txt

# 2. (re)gerar o dataset — opcional, já versionado
python data/generate_dataset.py

# 3. baseline (modelo base)
python src/evaluate.py --tag base

# 4. treinar o LoRA
python src/train_lora.py --epochs 3

# 5. avaliar com o adaptador
python src/evaluate.py --adapter adapter --tag lora

# inferência avulsa
python src/infer.py --adapter adapter "Quando chegar um webhook, mande um WhatsApp para Ana dizendo \"ok\""
```

### Stack

Python · PyTorch · 🤗 Transformers · PEFT (LoRA) · Datasets · Accelerate · Qwen2.5-0.5B-Instruct.

---

## 🇺🇸 English

### Results (before vs. after)

Evaluated on **100 held-out test examples** (no overlap with training), greedy decoding.
Base model: `Qwen/Qwen2.5-0.5B-Instruct`. Trained **locally on an RTX 3050 (4 GB)**.

| Metric | Base (zero-shot) | **+ LoRA** |
| --- | ---: | ---: |
| Valid JSON | 99% | **100%** |
| `trigger` accuracy | 56% | **100%** |
| `action` accuracy | 77% | **100%** |
| `params` accuracy | 0% | **100%** |
| **Exact match (full JSON)** | **0%** | **100%** |

The base model **understands** the request (77% correct action) but **does not honor the
output contract**: it invents action names, uses wrong `params` keys, wraps output in markdown
and sometimes hallucinates values. Training only **8.8M LoRA parameters (~1.6% of the model)**
makes the output follow the schema exactly. Details and samples in
[`results/metrics.md`](results/metrics.md).

> ℹ️ The dataset is **synthetic and closed-domain** (5 actions, 3 triggers), so the 100%
> ceiling reflects the model fully learning the format. The goal is to demonstrate the
> **fine-tuning pipeline and a measurable gain**, not to saturate a benchmark.

### The task

Input (PT-BR) → output (single-line JSON):

```
"Todo dia às 9h, envie um email para joao@empresa.com com assunto \"Bom dia\"."
→ {"action":"send_email","params":{"subject":"Bom dia","to":"joao@empresa.com"},"trigger":"agendamento"}
```

### How it works

- **Synthetic dataset** (`data/generate_dataset.py`): 800 deterministic examples
  (600 train / 100 val / 100 test) with **cross-split dedup** to prevent leakage.
- **Training** (`src/train_lora.py`): LoRA via PEFT (r=16, all attn+MLP projections),
  **loss only on the response** (prompt masked), `bf16`, **gradient checkpointing** to fit in
  4 GB. Base model frozen.
- **Evaluation** (`src/evaluate.py`): objective metrics (valid JSON, per-field accuracy, exact
  match) comparing base vs. adapter.
- **Trained adapter** committed in [`adapter/`](adapter/) (35 MB) — the repo is ready for
  inference out of the box.

### Reproduce

```bash
pip install -r requirements.txt        # + PyTorch matching your CUDA (see requirements.txt)
python src/evaluate.py --tag base                 # baseline
python src/train_lora.py --epochs 3               # train LoRA
python src/evaluate.py --adapter adapter --tag lora   # evaluate adapter
python src/infer.py --adapter adapter "Quando chegar um webhook, mande um WhatsApp para Ana dizendo \"ok\""
```

### Stack

Python · PyTorch · 🤗 Transformers · PEFT (LoRA) · Datasets · Accelerate · Qwen2.5-0.5B-Instruct.

---

<sub>Autor / Author: **Paulo Bueno** · [github.com/paulobueno164](https://github.com/paulobueno164)</sub>
