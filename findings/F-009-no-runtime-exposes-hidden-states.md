# F-009: No serving runtime we tested exposes hidden states; logprob access varies

| | |
|---|---|
| **Evidence level** | 1 · measured (Ollama), 0 · observed (Windows ML), plus cited documentation |
| **Setup** | Reference laptop: AMD Ryzen AI 7 PRO 350 (XDNA 2 NPU, Radeon 860M), Windows, Ollama 0.40.21 |
| **Experiment** | [EXP-002](../experiments/EXP-002-engine-validation/README.md); documentation review 2026-12-10 |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

To read neuralese below the output layer, you currently have to run the model yourself.

- **Measured.** Ollama 0.40.21 returns per-token logprobs with up to 20 alternatives on its
  native and OpenAI-compatible APIs, but no hidden states.
- **Cited.** No other serving runtime we reviewed exposes per-layer residual states either.
  Hosted APIs return at most 20 alternatives per token, and reasoning models return none.
- **Measured.** Ollama's GPU (Vulkan) runner crashed intermittently on the reference laptop.
  *Observed* later: its CPU runner crashed the same way, so the crashes are not GPU-specific.
- **Observed.** Windows ML saw the laptop's NPU, but offered no NPU execution provider.

## Evidence

*Measured* in [EXP-002](../experiments/EXP-002-engine-validation/results.md):

- Logprobs with `top_logprobs` 8 worked on Ollama's `/api/generate` for all six model tags.
- In the committed run, Ollama's GPU runner crashed once ("model runner has unexpectedly
  stopped"). The script unloaded the model and retried.

*Observed* (level 0; console output, not committed). EXP-002 ran five times on 2026-12-11:

| Runs | Outcome |
|---:|---|
| 2 | No crashes |
| 1 | One crash, then aborted (before retries were added) |
| 1 | Three consecutive crashes, which exhausted the retries at the time |
| 1 | The committed run, with one crash |

In a separate check, 16 isolated cold loads of the Qwen tags at default and 4,096-token
contexts all succeeded, so the trigger is unknown.

*Observed* (level 0, console output, not committed): CPU-only tags (`PARAMETER num_gpu 0`)
crashed with the same message twice. One crash was during the first EXP-002 run for
SmolLM2-360M on 2026-12-11; a rerun without crashes replaced that output. The other was
while capturing the website's examples on 2026-12-12, with Ollama 0.40.22. A retry
succeeded both times.

*Observed* (level 0, not scripted): `winml sys --list-device --list-ep` (winml-cli 0.5.0)
listed the NPU ("NPU Compute Accelerator Device", AMD, driver 32.0.20102.4480). Its only
execution providers were `WinMLCGExecutionProvider` (GPU), `CPUExecutionProvider` and
`DmlExecutionProvider` (GPU).

*Cited*, documentation reviewed 2026-12-10:

| Runtime | Logprobs | Hidden states |
|---|---|---|
| OpenAI / Azure OpenAI chat completions | `top_logprobs` 0–20; not for reasoning models ([OpenAI](https://developers.openai.com/api/docs/guides/latest-model.md), [Azure](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/reasoning)) | No |
| Ollama ≥ 0.12.11 | Native and OpenAI-compatible, 0–20 ([release notes](https://github.com/ollama/ollama/releases/tag/v0.12.11)) | No |
| llama.cpp server / Docker Model Runner | `n_probs`, OpenAI-compatible logprobs ([llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server), [DMR](https://docs.docker.com/ai/model-runner/)) | Final-layer embeddings only |
| vLLM | Up to `max_logprobs` (default 20) ([docs](https://docs.vllm.ai/)) | No (accepts prompt embeddings as input) |
| Foundry Local | Not documented in the REST reference ([reference](https://learn.microsoft.com/en-us/azure/foundry-local/reference/reference-rest)) | No |
| Lemonade Server (AMD NPU) | Documented for its OpenAI API; support on NPU backends UNVERIFIED ([docs](https://github.com/lemonade-sdk/lemonade/blob/main/docs/api/openai.md)) | Not documented |

## Interpretation

*Interpreted.* For closed models, probability transcripts are the only neuralese available
to outsiders. For open models, hidden-state research needs an instrumented engine like the
lab's. Serving runtimes optimize for generation, not inspection. A runtime crash also
silently loses evidence, so experiments must record and survive crashes, as EXP-002 does.

## Limitations

- The Windows ML observation comes from one machine and one CLI version, and is not
  scripted.
- Documentation changes quickly. Each row reflects what was published on 2026-12-10.
- "No hidden states" means no documented API. Modified builds or exported graphs can expose
  them ([P-010](../problems/P-010-accelerated-hidden-states.md)).

## Open questions

- Which NPU runtimes can export intermediate states, and at what speed?
- What triggers the runner crashes, seen on both the Vulkan GPU runner and the CPU runner,
  and do they occur on other machines?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Reference laptop, as above | Original |
