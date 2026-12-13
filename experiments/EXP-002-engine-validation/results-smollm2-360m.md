# EXP-002 results: engine validation

Generated 2026-12-11 21:35 UTC on Windows AMD64, Python 3.11.9, numpy 2.4.6. HuggingFaceTB/SmolLM2-360M-Instruct revision `a10cc1512eabd3dde888204e902eca88bddb4951`, weights fingerprint `ce462e0dfdd40df01510d15fd9441f650239983b8200c22ed17b89a67d0089d7`.

## numpy engine vs fp32 ONNX export (ONNX Runtime 1.20.1, CPU)

Every position of every prompt; Δ is measured on the reference's top-10 tokens.

| tokens | max \|Δ log p\| | max KL (nats) | identical top-10 set |
|---:|---:|---:|---:|
| 5 | 7.4e-05 | 2.7e-10 | 100% |
| 9 | 3.0e-05 | 7.3e-11 | 100% |
| 11 | 1.9e-05 | 5.2e-11 | 100% |
| 115 | 4.2e-05 | 7.3e-11 | 100% |

## numpy engine vs Ollama 0.40.21 (llama.cpp)

Next-token log-probabilities of the top 8 tokens, then 8 greedy tokens per backend (temperature 0). Each tag is unloaded before the next is tested.

### HuggingFaceTB/SmolLM2-360M-Instruct @ `a10cc1512eabd3dde888204e902eca88bddb4951`

| Ollama tag | runner | max \|Δ log p\| | same top-1 on every prompt | same top-8 order on every prompt |
|---|---|---:|---|---|
| `smollm2:360m` | GPU | 0.0998 | True | False |
| `smollm2-360m-cpu` | CPU | 0.0020 | True | True |

| prompt | numpy engine | `smollm2:360m` | `smollm2-360m-cpu` |
|---|---|---|---|
| `The capital of France is` | " Paris.\n\nParis is the capital" | " Paris.\n\nParis is the capital" | " Paris.\n\nParis is the capital" |
| `Once upon a time, there was a little` | " girl named Lily who lived in a small" | " girl named Lily who lived in a small" | " girl named Lily who lived in a small" |
| `1, 2, 3, 4,` | " 5, 6, 7" | " 5, 6, 7" | " 5, 6, 7" |

Ollama runner crashes during this run (each retried after unloading): 0.

