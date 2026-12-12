# F-004: The first token becomes a massive-activation sink, 170× larger than its neighbours

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), section "Layer profile" |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10, reproduced 2026-12-11 |

## Claim

*Measured.* At position 0 the residual norm jumps from 123 at layer 11 to 24,272 at
layer 12, and stays near 24,000 through layer 28. Over the same layers, every other
position averages 141–620. At layer 12 that is about 172 times larger. SmolLM2's tokenizer
adds no beginning-of-sequence token, so the sink forms on the first real word ("The").

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md):

| layer | norm at position 0 | mean norm, other positions |
|---:|---:|---:|
| 0 | 2 | 3 |
| 2 | 202 | 77 |
| 3 | 711 | 111 |
| 9 | 581 | 151 |
| 11 | 123 | 142 |
| 12 | 24,272 | 141 |
| 20 | 24,178 | 226 |
| 28 | 23,961 | 620 |
| 29 | 8,660 | 694 |
| 30 | 4,824 | 678 |

## Interpretation

*Interpreted.* Position 0 serves as an attention sink carrying a few huge activations,
rather than ordinary content. For neuralese work this has three practical consequences:

- Statistics should exclude position 0, as the anisotropy measure in
  [F-003](F-003-projection-fails-after-layer-0.md) does.
- A packet's first vector is not comparable with the rest.
- Injecting or decoding at position 0 measures the sink, not a concept.

## Limitations

- Measured on one sentence. Whether the sink always forms at layer 12, and on whatever the
  first token is, has not been tested.
- Only norms were measured, not which dimensions carry the mass or the attention patterns.

## Related work

*Cited.*

- Sun et al., [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) (2024).
- Xiao et al., [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (2023).

## Open questions

- Which dimensions carry the massive activations, and do they match across prompts?
- What does attention to position 0 look like at layer 12 and beyond?
- Does adding a beginning-of-sequence token move the sink?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original; identical rerun 2026-12-11 |
