# F-008: Probability transcripts depend on the runtime backend, not just the model

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Models** | SmolLM2-135M-Instruct, SmolLM2-360M-Instruct, Qwen2.5-0.5B-Instruct, Qwen3-0.6B (F16 tags in Ollama 0.40.21) |
| **Experiment** | [EXP-002](../experiments/EXP-002-engine-validation/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* The same weights, served by the same Ollama version, give different next-token
log-probabilities depending on whether Ollama runs them on the CPU or on the GPU (Vulkan,
AMD Radeon 860M).

- **CPU runner:** within 0.008 nats of the fp32 reference engine on all four models.
- **GPU runner:** deviates by up to 0.075 (SmolLM2-135M), 0.100 (SmolLM2-360M), 0.204
  (Qwen2.5-0.5B) and 0.076 (Qwen3-0.6B) nats, and reorders the top-8 alternatives for three
  of the four models.
- **Greedy continuations:** at temperature 0, all 8-token continuations still matched on
  the tested prompts.
- **Determinism:** for the first three models, the GPU deviations were identical across two
  complete runs, so they come from the backend's arithmetic, not from randomness.
  SmolLM2-360M was run once.

## Evidence

From [`results.md`](../experiments/EXP-002-engine-validation/results.md) and
[`results-smollm2-360m.md`](../experiments/EXP-002-engine-validation/results-smollm2-360m.md):

| Model | CPU runner max \|Δ log p\| | GPU runner max \|Δ log p\| | GPU top-8 order same as reference |
|---|---:|---:|---|
| SmolLM2-135M | 0.0043 | 0.0750 | yes |
| SmolLM2-360M | 0.0020 | 0.0998 | no |
| Qwen2.5-0.5B | 0.0080 | 0.2040 | no |
| Qwen3-0.6B | 0.0047 | 0.0757 | no |

## Interpretation

*Interpreted.* A probability transcript is a measurement of the model *and* the serving
stack. Entropy, margins, branch points and the ordering of alternatives can shift by
amounts that matter: 0.2 nats is a 22% change in probability. Comparisons between
transcripts are only meaningful when the endpoint, runtime, version and backend are
recorded, which the evidence standard now requires.

## Limitations

- One GPU (an integrated AMD Radeon 860M with the Vulkan backend), one Ollama version, and
  four prompts per model.
- Greedy text agreed on every prompt tested here. Near-ties elsewhere could flip, but this
  experiment did not observe one.

## Correction

An earlier internal draft of this project's notes claimed that the GPU and CPU runners
chose different greedy tokens ("Paris. It" versus "Paris. Paris"). Those requests did not
set a temperature, so Ollama sampled at its default. The difference was sampling, not the
backend. EXP-002 measures the backends properly, at temperature 0.

## Related work

- *Cited.* [Ollama v0.12.11](https://github.com/ollama/ollama/releases/tag/v0.12.11)
  introduced logprobs. Support is backend-dependent; for example, v0.21.1 added logprobs to
  the MLX runner "for compatible models".

## Open questions

- How large are backend effects on other GPUs (CUDA, Metal, ROCm) and with quantized
  weights such as Q4_K_M?
- Which transcript statistics are robust to backend differences?
  [P-007](../problems/P-007-what-logprobs-reveal.md) needs to know.

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350 (Radeon 860M, Vulkan), Windows, Ollama 0.40.21 | Original. Identical numbers in two complete runs |
