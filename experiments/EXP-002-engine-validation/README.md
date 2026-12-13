# EXP-002: Engine validation against independent implementations

| | |
|---|---|
| **Question** | Does the numpy engine compute the published models exactly? And how much do other runtimes differ from each other? |
| **Models** | SmolLM2-135M-Instruct @ `12fd25f7`, SmolLM2-360M-Instruct @ `a10cc151`, Qwen2.5-0.5B-Instruct @ `7ae55760`, Qwen3-0.6B @ `c1899de2` |
| **References** | The official fp32 ONNX export, run with ONNX Runtime on CPU; Ollama (llama.cpp) F16 on its GPU (Vulkan) and CPU runners |
| **Supports** | [F-001](../../findings/F-001-engine-matches-reference-runtimes.md), [F-008](../../findings/F-008-runtime-backend-changes-transcripts.md), [F-009](../../findings/F-009-no-runtime-exposes-hidden-states.md) |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete. Raw output in [`results.md`](results.md), and for SmolLM2-360M in [`results-smollm2-360m.md`](results-smollm2-360m.md) |

## Why

Every readout in this repository is only as good as the engine that computes the hidden
states. A 300-line numpy re-implementation could be subtly wrong. Typical slips are the
RoPE layout, grouped-query attention, Q/K normalization, or tied versus untied heads.
Every layer-transcript finding depends on this experiment.

## Protocol

1. **ONNX.** Run the official fp32 ONNX export of SmolLM2-135M-Instruct (and, separately,
   SmolLM2-360M-Instruct) at the same commit, with a pinned SHA-256, on prompts of 5–115
   tokens. At *every position*, compare the log-probabilities of the reference's top 10
   tokens and the full-distribution KL divergence.
2. **Ollama.** For each pair of a Hugging Face repository and an Ollama tag:
   - compare next-token log-probabilities of Ollama's top 8 on four prompts
     (`neuralese.lab.verify`);
   - record whether Ollama ran the tag on CPU or GPU (`/api/ps`);
   - compare 8-token greedy continuations from each backend.

## Run it

```sh
pip install -e ".[local]" onnxruntime
ollama pull smollm2:135m && ollama pull qwen2.5:0.5b-instruct-fp16 && ollama pull qwen3:0.6b-fp16
# CPU-only variants of each tag (num_gpu 0 keeps Ollama off the GPU):
printf 'FROM smollm2:135m\nPARAMETER num_gpu 0\n' > Modelfile.cpu && ollama create smollm2-cpu -f Modelfile.cpu
printf 'FROM qwen2.5:0.5b-instruct-fp16\nPARAMETER num_gpu 0\n' > Modelfile.cpu && ollama create qwen2.5-cpu -f Modelfile.cpu
printf 'FROM qwen3:0.6b-fp16\nPARAMETER num_gpu 0\n' > Modelfile.cpu && ollama create qwen3-cpu -f Modelfile.cpu
python experiments/EXP-002-engine-validation/run.py \
  --ollama HuggingFaceTB/SmolLM2-135M-Instruct=smollm2:135m \
  --ollama HuggingFaceTB/SmolLM2-135M-Instruct=smollm2-cpu \
  --ollama Qwen/Qwen2.5-0.5B-Instruct=qwen2.5:0.5b-instruct-fp16 \
  --ollama Qwen/Qwen2.5-0.5B-Instruct=qwen2.5-cpu \
  --ollama Qwen/Qwen3-0.6B=qwen3:0.6b-fp16 \
  --ollama Qwen/Qwen3-0.6B=qwen3-cpu > experiments/EXP-002-engine-validation/results.md
```

On Windows PowerShell, write each Modelfile with, for example,
`"FROM smollm2:135m`nPARAMETER num_gpu 0" | Set-Content Modelfile.cpu`. Without `--ollama`,
the script runs only the ONNX comparison. Expect a 540 MB ONNX download, about 4 GB of
Ollama models, and about 5 minutes.

SmolLM2-360M, which the atlas ([EXP-004](../EXP-004-atlas/README.md)) uses, is checked the
same way against its own fp32 ONNX export (1.45 GB) and against Ollama:

```sh
ollama pull smollm2:360m
printf 'FROM smollm2:360m\nPARAMETER num_gpu 0\n' > Modelfile.cpu && ollama create smollm2-360m-cpu -f Modelfile.cpu
python experiments/EXP-002-engine-validation/run.py --onnx-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --ollama HuggingFaceTB/SmolLM2-360M-Instruct=smollm2:360m \
  --ollama HuggingFaceTB/SmolLM2-360M-Instruct=smollm2-360m-cpu > experiments/EXP-002-engine-validation/results-smollm2-360m.md
```

`--skip-onnx` runs only the Ollama comparisons, for models without an ONNX export.

If Ollama's model runner crashes ("model runner has unexpectedly stopped"; seen on both
its GPU and CPU runners), the script unloads the model, retries, and reports the number of
crashes in its output.

## Results

See [`results.md`](results.md) and [`results-smollm2-360m.md`](results-smollm2-360m.md) for
the full tables, and
[F-001](../../findings/F-001-engine-matches-reference-runtimes.md) and
[F-008](../../findings/F-008-runtime-backend-changes-transcripts.md) for the claims.

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | AMD Ryzen AI 7 PRO 350 (Radeon 860M, Vulkan), Windows | Python 3.11.9, numpy 2.4.6, ONNX Runtime 1.20.1, Ollama 0.40.21 | Original, 2026-12-11; SmolLM2-360M added the same day |
