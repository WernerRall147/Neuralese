# F-002: The logit lens is uninformative for the first three-quarters of SmolLM2-135M

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), section "Layer profile"; across models: [EXP-004](../experiments/EXP-004-atlas/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10, reproduced 2026-12-11 |

## Claim

*Measured.* On a 19-token factual sentence, the logit lens's top-1 prediction matches the
final layer's on at least half of the positions only from layer 24 of 30. Through layer 23
the lens distribution stays 19–29 bits (KL divergence) away from the final distribution.

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md), every layer for
"The Eiffel Tower is located in the city of Paris, which is the capital of France.":

| layer | next-token median rank | agrees with final | KL to final (bits) |
|---:|---:|---:|---:|
| 1 | 30 | 11% | 22.0 |
| 6 | 46 | 16% | 23.3 |
| 11 | 28 | 16% | 28.6 |
| 16 | 19 | 11% | 26.6 |
| 20 | 16 | 32% | 23.6 |
| 23 | 6 | 47% | 19.1 |
| 24 | 5 | 53% | 11.6 |
| 26 | 2 | 53% | 6.5 |
| 28 | 1 | 68% | 3.2 |
| 30 | 1 | 100% | 0.0 |

KL falls steeply only after layer 23 (19.1 → 11.6 → 7.7 → 6.5 bits).

*Observed (illustration).* `neuralese-lab lens "The capital of France is"` shows the same
pattern: early and middle layers mostly "predict" punctuation and function words
(`,` `.` `-` `and`), and " Paris" appears only in the last layers.

## Across models

*Measured* in [EXP-004](../experiments/EXP-004-atlas/README.md) with the same protocol.
Relative depth in brackets.

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| ≥50% agreement with final, profile sentence, from | 24 (0.80) | 27 (0.84) | 21 (0.88) | 22 (0.79) |
| … on the six identity sentences, from | 27 (0.90) | 32 (1.00) | 24 (1.00) | 26 (0.93) |
| KL to final before that, layers 1 on (bits) | 19.1–28.6 | 5.9–21.5 | 6.5–19.9 | 3.8–16.9 |

The late readability holds in all four models. The 19–29-bit plateau is specific to
SmolLM2-135M; the larger models stay 4–22 bits away. Trained linear maps read the
prediction far earlier: see [F-012](F-012-linear-shortcut-reads-early.md).

## Interpretation

*Interpreted.* For most of the network, SmolLM2's residual stream is not expressed in the
basis of its output vocabulary. Reading those layers through the final unembedding shows
the probe's bias, not the model's "thoughts". This matches the failure modes Belrose et
al. document for other model families, and argues for trained per-layer translators
(tuned lenses) before interpreting early and middle layers.

## Limitations

- One sentence per model (19–20 positions), on four models
  ([EXP-004](../experiments/EXP-004-atlas/README.md)).
- The 50% threshold for "readable" was chosen for convenience.
- The logit lens uses SmolLM2's tied embedding matrix; models with untied heads may behave
  differently. All four atlas models tie their embeddings.

## Related work

*Cited.*

- nostalgebraist, [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (2020).
- Belrose et al., [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112)
  report that the logit lens fails on BLOOM, GPT-Neo and OPT-125M, and is biased across
  layers.
- Wendler et al., [Do Llamas Work in English?](https://aclanthology.org/2024.acl-long.820/) (ACL 2024)
  find three logit-lens phases in Llama-2.

## Open questions

- Does the curve hold for models above 1B parameters, and for families with untied output
  heads? See [P-008](../problems/P-008-neuralese-atlas.md).
- How much of the gap does a tuned lens close, beyond the linear shortcut? See
  [P-001](../problems/P-001-tuned-lenses.md).

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original; identical rerun 2026-12-11 |
