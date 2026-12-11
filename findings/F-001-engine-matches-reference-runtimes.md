# F-001: A 300-line numpy engine reproduces SmolLM2-135M and SmolLM2-360M exactly, and Qwen2.5 and Qwen3 closely

| | |
|---|---|
| **Evidence level** | 2 · replicated against independent implementations |
| **Models** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, `HuggingFaceTB/SmolLM2-360M-Instruct` @ `a10cc151`, `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae55760`, `Qwen/Qwen3-0.6B` @ `c1899de2` |
| **Experiment** | [EXP-002](../experiments/EXP-002-engine-validation/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* The lab's numpy engine, which every layer-level finding depends on, computes the
same distributions as independent implementations:

- **SmolLM2-135M-Instruct and SmolLM2-360M-Instruct vs their official fp32 ONNX exports
  (ONNX Runtime).** The largest log-probability difference over the reference's top 10
  tokens, at every position of prompts up to 115 tokens, is 3.2 × 10⁻⁵ and 7.4 × 10⁻⁵. The
  KL divergence is at most 4 × 10⁻¹¹ and 2.7 × 10⁻¹⁰ nats, and the top-10 sets are
  identical at 100% of positions.
- **All four models vs Ollama's F16 CPU runner (llama.cpp).** The largest difference is
  0.0043 (SmolLM2-135M), 0.0020 (SmolLM2-360M), 0.0080 (Qwen2.5-0.5B) and 0.0047 (Qwen3-0.6B)
  nats, with identical top-1 tokens and top-8 ordering on every prompt, and identical
  8-token greedy continuations.

## Evidence

From [`results.md`](../experiments/EXP-002-engine-validation/results.md) and, for
SmolLM2-360M, [`results-smollm2-360m.md`](../experiments/EXP-002-engine-validation/results-smollm2-360m.md):

| Reference | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---:|---:|---:|---:|
| fp32 ONNX export, max \|Δ log p\| | 3.2e-05 | 7.4e-05 | — | — |
| Ollama F16, CPU runner, max \|Δ log p\| | 0.0043 | 0.0020 | 0.0080 | 0.0047 |
| Ollama F16, GPU runner, max \|Δ log p\| | 0.0750 | 0.0998 | 0.2040 | 0.0757 |
| Same top-1 on every prompt (CPU / GPU) | yes / yes | yes / yes | yes / yes | yes / yes |
| Same top-8 order on every prompt (CPU / GPU) | yes / yes | yes / no | yes / no | yes / no |

The unit tests also check the vectorised attention against an independent loop-based
implementation, covering grouped-query attention, RoPE, Q/K/V biases and Q/K norms.

## Interpretation

*Interpreted.* Agreement at float32 precision with the official exports means the engine
implements the SmolLM2 models exactly. Agreement to within about 0.01 nats with an F16
implementation on all four models means the `qwen2` and `qwen3` paths (biases, Q/K norms,
untied heads, padded vocabularies) are correct too. The larger GPU deviations come from
the backend, not from the engine ([F-008](F-008-runtime-backend-changes-transcripts.md)).

## Limitations

- The ONNX comparison covers the two SmolLM2 models only; no official fp32 export was used
  for the Qwen models.
- Four prompts per model for the Ollama comparison.
- F16 references cannot confirm digits beyond about 10⁻².

## Related work

- *Cited.* [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

## Open questions

- Validate the Qwen models against an fp32 reference (an ONNX export or PyTorch).
- Validate further architectures before adding them to the engine
  ([P-010](../problems/P-010-accelerated-hidden-states.md)).

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6, ONNX Runtime 1.20.1, Ollama 0.40.21 | Original. GPU and CPU numbers identical across two complete runs. SmolLM2-360M added later the same day; its Ollama numbers were identical across two runs |
