# F-003: Nearest-embedding decoding fails from the first layer on

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), sections "Layer profile" and "Token identity across depth"; across models: [EXP-004](../experiments/EXP-004-atlas/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10, reproduced 2026-12-11 |

## Claim

*Measured.* Matching a residual vector to the input embedding with the highest cosine
similarity identifies its token for 100% of 52 word tokens at layer 0, and for 0–4% at
every later layer measured. After layer 0, the current token's median cosine rank never
gets better than 10,894 of 49,152. Anisotropy (the mean cosine between different
positions) rises from 0.12 at layer 0 to between 0.54 and 0.72 from layer 2 onward.

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md):

| layer | current-token median rank (of 49,152) | anisotropy | nearest embedding = token (52 words) |
|---:|---:|---:|---:|
| 0 | 1 | 0.12 | 100% |
| 1 | 43,252 | 0.29 | 0% |
| 2 | 48,360 | 0.58 | 4% |
| 12 | 47,251 | 0.61 | 0% |
| 24 | 10,894 | 0.63 | 0% |
| 30 | 15,278 | 0.54 | 0% |

## Across models

*Measured* in [EXP-004](../experiments/EXP-004-atlas/README.md) with the same protocol:

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| Nearest embedding = token, layer 0 | 100% | 100% | 100% | 100% |
| … best layer after 0 | 4% | 2% | 0% | 34% (layer 1) |
| Anisotropy, layer 0 | 0.12 | 0.11 | 0.10 | 0.07 |
| Anisotropy, layer 2 on | 0.54–0.72 | 0.59–0.76 | 0.26–0.72 | 0.35–0.79 |

Projection fails at once in three models. In Qwen3-0.6B it decays over the first few
layers instead: 34% at layer 1, 13% at layer 2, 6% at layer 4, and at most 2% from
layer 6. In SmolLM2-135M, a linear probe still names 74–100% of held-out tokens through
layer 23, mostly for token types it has seen in training: see
[F-013](F-013-identity-linearly-decodable-in-illegible-band.md).

## Interpretation

*Interpreted.* After the first block, all residual states point into a narrow cone, so
cosine similarity to the input embeddings stops carrying identity. Projecting neuralese
onto the nearest word is unreliable for almost every layer of this model. As
[F-005](F-005-self-verbalization-outlasts-projection.md) shows, that does not mean the
identity information is gone, only that this readout cannot see it.

## Limitations

- Anisotropy and ranks come from one 19-token sentence; identity accuracy comes from 52
  tokens in six sentences. Four models in [EXP-004](../experiments/EXP-004-atlas/README.md).
- Plain cosine is used, without mean-centring or whitening. Both are known to reduce
  anisotropy effects and might partly rescue the readout.

## Related work

*Cited.*

- Ethayarajh, [How Contextual are Contextualized Word Representations?](https://aclanthology.org/D19-1006/)
  (EMNLP 2019): representations are anisotropic in every layer.
- Timkey & van Schijndel, [All Bark and No Bite](https://arxiv.org/abs/2109.04404)
  (EMNLP 2021): a few "rogue dimensions" can dominate cosine similarity.
- Khashabi et al., [Prompt Waywardness](https://aclanthology.org/2022.naacl-main.266/)
  (NAACL 2022): nearest-token projections of continuous prompts can be arbitrary.

## Open questions

- Does mean-centring, whitening or removing rogue dimensions restore nearest-token
  identity in middle layers?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original; identical rerun 2026-12-11 |
