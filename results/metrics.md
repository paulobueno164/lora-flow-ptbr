# Resultados — antes vs. depois do LoRA

Avaliação no conjunto de **teste** (`data/test.jsonl`, 100 exemplos, sem sobreposição
com o treino). Modelo base: `Qwen/Qwen2.5-0.5B-Instruct`. Decodificação gulosa (greedy).

| Métrica | Base (zero-shot) | + LoRA | Δ |
| --- | ---: | ---: | ---: |
| JSON válido | 99,0% | **100,0%** | +1,0 |
| Acurácia do `trigger` | 56,0% | **100,0%** | +44,0 |
| Acurácia da `action` | 77,0% | **100,0%** | +23,0 |
| Acurácia dos `params` | 0,0% | **100,0%** | +100,0 |
| **Exact match (JSON inteiro)** | **0,0%** | **100,0%** | **+100,0** |

## Leitura

- O modelo base **entende** o pedido (acerta a ação 77% das vezes) mas **não segue o
  contrato de saída**: inventa nomes de ação (`get_pedido`, `adicionar_linha_planilha`),
  usa chaves erradas em `params` (`task_name` em vez de `app`/`title`, `text` em vez de
  `message`), envolve a resposta em markdown e até alucina valores (um e-mail inexistente
  para o destinatário do WhatsApp). Por isso `params_acc` e `exact_match` ficam em 0%.
- Após o LoRA (8,8M de parâmetros treináveis, ~1,6% do modelo), a saída passa a respeitar
  **exatamente** o schema — 100% de exact match no teste.
- O dataset é **sintético e de domínio fechado** (5 ações, 3 gatilhos), então o teto de
  100% reflete o modelo aprendendo plenamente o formato. Em dados reais/ruidosos espera-se
  um número menor; o objetivo aqui é demonstrar o **pipeline de fine-tuning e o ganho
  mensurável**, não saturar um benchmark.
