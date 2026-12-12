# P-010: Hidden-state access on GPUs and NPUs

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium (engineering) |
| **Compute** | GPU or NPU |
| **Builds on** | [F-001](../findings/F-001-engine-matches-reference-runtimes.md), [F-009](../findings/F-009-no-runtime-exposes-hidden-states.md), [F-010](../findings/F-010-blas-threads.md) |

## Why it matters

The numpy engine reads and patches every layer, and it is fast enough for models up to
about 0.6B on a laptop CPU. Larger models need accelerators. None of the serving runtimes
we tested expose per-layer states
([F-009](../findings/F-009-no-runtime-exposes-hidden-states.md)), and on our NPU laptop no
NPU execution provider was even registered.

## What we know

- *Measured.* The numpy engine matches the official fp32 ONNX export of SmolLM2-135M to
  3.2 × 10⁻⁵ in log-probability ([F-001](../findings/F-001-engine-matches-reference-runtimes.md)).
- *Measured.* Windows ML listed the AMD XDNA 2 NPU on the reference laptop but registered
  only CPU, DirectML and WinML GPU execution providers.
- *Cited.* llama.cpp exposes final-layer embeddings only; ONNX Runtime GenAI returns named
  model outputs, so hidden states require an export that includes them.

## Suggested approach

1. Export ONNX graphs for SmolLM2 and Qwen that output every residual state and accept
   patched states as optional inputs.
2. Validate each against the numpy engine, as in
   [EXP-002](../experiments/EXP-002-engine-validation/README.md).
3. Benchmark on CPU, DirectML (GPU) and any NPU execution provider you have.
4. Add an optional `--backend onnx` to the engine loader.

## Success criteria

- Hidden states agree with the numpy engine to within 1 × 10⁻³ relative error (fp32), or a
  documented tolerance (fp16).
- A speedup measured on at least one accelerator for a model of 1B parameters or more.

## Getting started

- EXP-002's script already loads the official ONNX export and compares logits; extend it
  to hidden states.
- Keep the numpy engine as the reference implementation.
