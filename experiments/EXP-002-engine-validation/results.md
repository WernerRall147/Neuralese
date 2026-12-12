# EXP-002 results: engine validation

Generated 2026-12-11 16:35 UTC on Windows AMD64, Python 3.11.9, numpy 2.4.6. HuggingFaceTB/SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, weights fingerprint `d70cff434dcc5e48fc7c8d9bddb7a22e27863f46cc0bae8cab38b9f6361ee759`.

## numpy engine vs fp32 ONNX export (ONNX Runtime 1.20.1, CPU)

Every position of every prompt; Δ is measured on the reference's top-10 tokens.

| tokens | max \|Δ log p\| | max KL (nats) | identical top-10 set |
|---:|---:|---:|---:|
| 5 | 1.8e-05 | 4.0e-11 | 100% |
| 9 | 2.3e-05 | 2.9e-11 | 100% |
| 11 | 2.6e-05 | 2.3e-11 | 100% |
| 115 | 3.2e-05 | 2.6e-11 | 100% |

## numpy engine vs Ollama 0.40.21 (llama.cpp)

Next-token log-probabilities of the top 8 tokens, then 8 greedy tokens per backend (temperature 0). Each tag is unloaded before the next is tested.

### HuggingFaceTB/SmolLM2-135M-Instruct @ `12fd25f77366fa6b3b4b768ec3050bf629380bac`

| Ollama tag | runner | max \|Δ log p\| | same top-1 on every prompt | same top-8 order on every prompt |
|---|---|---:|---|---|
| `smollm2:135m` | GPU | 0.0750 | True | True |
| `smollm2-cpu` | CPU | 0.0043 | True | True |

| prompt | numpy engine | `smollm2:135m` | `smollm2-cpu` |
|---|---|---|---|
| `The capital of France is` | " Paris. Paris is the largest city in" | " Paris. Paris is the largest city in" | " Paris. Paris is the largest city in" |
| `Once upon a time, there was a little` | " girl named Lily who lived in a small" | " girl named Lily who lived in a small" | " girl named Lily who lived in a small" |
| `1, 2, 3, 4,` | " 5, 6, 7" | " 5, 6, 7" | " 5, 6, 7" |

### Qwen/Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775`

| Ollama tag | runner | max \|Δ log p\| | same top-1 on every prompt | same top-8 order on every prompt |
|---|---|---:|---|---|
| `qwen2.5:0.5b-instruct-fp16` | GPU | 0.2040 | True | False |
| `qwen2.5-cpu` | CPU | 0.0080 | True | True |

| prompt | numpy engine | `qwen2.5:0.5b-instruct-fp16` | `qwen2.5-cpu` |
|---|---|---|---|
| `The capital of France is` | " Paris. It is the largest city in" | " Paris. It is the largest city in" | " Paris. It is the largest city in" |
| `Once upon a time, there was a little` | " girl named Lily. She loved to play" | " girl named Lily. She loved to play" | " girl named Lily. She loved to play" |
| `1, 2, 3, 4,` | " 5, 6, 7" | " 5, 6, 7" | " 5, 6, 7" |

### Qwen/Qwen3-0.6B @ `c1899de289a04d12100db370d81485cdf75e47ca`

| Ollama tag | runner | max \|Δ log p\| | same top-1 on every prompt | same top-8 order on every prompt |
|---|---|---:|---|---|
| `qwen3:0.6b-fp16` | GPU | 0.0757 | True | False |
| `qwen3-cpu` | CPU | 0.0047 | True | True |

| prompt | numpy engine | `qwen3:0.6b-fp16` | `qwen3-cpu` |
|---|---|---|---|
| `The capital of France is` | " Paris. The capital of Italy is Rome" | " Paris. The capital of Italy is Rome" | " Paris. The capital of Italy is Rome" |
| `Once upon a time, there was a little` | " girl who lived in a village. She" | " girl who lived in a village. She" | " girl who lived in a village. She" |
| `1, 2, 3, 4,` | " 5, 6, 7" | " 5, 6, 7" | " 5, 6, 7" |

Ollama runner crashes during this run (each retried after unloading): 1 (smollm2:135m).

