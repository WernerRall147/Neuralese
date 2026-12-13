# F-013: The illegible band is not empty: token identity stays linearly decodable there, but mostly for familiar tokens

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-005](../experiments/EXP-005-linear-readouts/README.md), sections "Reading the current token", "Out of domain" and "The same word tokens as EXP-001", and the supplement [`unseen-types.md`](../experiments/EXP-005-linear-readouts/unseen-types.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-11 |

## Claim

*Measured.* For each layer, an identity probe was fitted in closed form on 30,226 positions
of *Alice's Adventures in Wonderland*. It is an affine map from the residual state to the
current token's input embedding, decoded by the nearest of all 49,152 embeddings. On 7,620
held-out positions:

1. **The probe reads the band.** In the illegible band (layers 18–23), it names the current
   token for 74–75% of positions, and still 60% at layer 30. The raw nearest embedding
   names at most 2% from layer 1 on.
2. **On EXP-001's own words**, the 46 word tokens of its six sentences, the probe names
   41–48% at layers 18–24. The model's verbalization names 0–7% and the nearest embedding
   none.
3. **Memorization explains part of it.** A control probe, fitted to map every token to the
   embedding of a randomly assigned other token, can only succeed by memorizing token
   types. It names 54–56% in the band, so the identity probe's selectivity there is 18–21
   points.
4. **Generalization fails beyond the first layers.** On the 523 positions whose token type
   never occurs in the training text, the probe names 98% at layer 1, 39% at layer 6, 14%
   at layer 12 and 8–11% in the band. The control names 0% at every layer. Two-thirds of
   these positions (349) are single-token words, such as " witness", " evidence" and
   " jurors" from the trial chapters. The rest are pieces of longer words.
5. **The previous token is decodable too**, at 47% at layer 2 and 33–43% in the band,
   against 24% at layer 0, which is what the current token alone predicts.

Out of domain (*The Adventures of Sherlock Holmes*), the band reads 64–65% with the
identity probe, 44–46% with the control and 6–8% on unseen types.

## Evidence

From [`results.md`](../experiments/EXP-005-linear-readouts/results.md), held-out Alice:

| layer | nearest embedding | identity probe | control probe | identity probe, unseen types | previous-token probe |
|---:|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 76% | 100% | 24% |
| 1 | 1% | 100% | 76% | 98% | 28% |
| 2 | 0% | 97% | 71% | 80% | 47% |
| 6 | 0% | 89% | 66% | 39% | 39% |
| 12 | 0% | 80% | 59% | 14% | 44% |
| 18 | 0% | 75% | 54% | 8% | 43% |
| 23 | 2% | 74% | 56% | 11% | 33% |
| 30 | 2% | 60% | 46% | 2% | 27% |

The same 46 word tokens as EXP-001:

| layer | nearest embedding | verbalized by the model | identity probe |
|---:|---:|---:|---:|
| 0 | 100% | 83% | 100% |
| 6 | 0% | 74% | 76% |
| 12 | 0% | 50% | 54% |
| 16 | 0% | 20% | 43% |
| 18 | 0% | 7% | 46% |
| 21 | 0% | 0% | 46% |
| 24 | 0% | 0% | 46% |
| 30 | 0% | 0% | 35% |

## Interpretation

*Interpreted.* The illegible band is illegible to the model's own verbalization and to
projection onto the vocabulary, but it is not empty. A linear readout finds the current
token, the previous token and the forming prediction
([F-012](F-012-linear-shortcut-reads-early.md)) side by side.

What it finds is not the input embedding in disguise. After the first few layers, identity
is linearly decodable mainly for token types the probe has seen. Unseen types are almost
never recovered, and most of them are ordinary single-token words. So the stream
re-encodes token identity in a basis that must be learned type by type, rather than
rotating the embedding space. This resembles the early-layer "erasure" of token-level
information that Feucht et al. report for multi-token words and named entities. Here
two-thirds of the unseen positions are single-token words, so erasure is at most part of
the explanation.

For readers of neuralese, this has two consequences. Verbalization fails in the band
because of how we ask, not because the information is gone. A better question, for example
patching into an earlier layer ([P-009](../problems/P-009-verbalization-prompts.md)), may
succeed. A general-purpose translator, though, will have to handle a vocabulary that the
model re-encodes as it goes.

## Limitations

- One model (SmolLM2-135M), one training text and two test texts. The atlas models have not
  been probed.
- Linear probes only. A non-linear probe might generalize to unseen types, at the cost of
  more capacity to memorize.
- "Unseen" mixes rarity with novelty, and depends on the training text. Held-out
  positions include repeats of the same unseen types (367 types over 523 positions).
- 46 tokens for the comparison with verbalization. The probe was fitted on Alice, while the
  EXP-001 sentences are everyday modern English.

## Related work

*Cited.*

- Alain & Bengio, [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644)
  (2016): linear probes as a measure of what each layer makes accessible.
- Hewitt & Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368)
  (2019): control tasks and selectivity, which this finding adapts to token identity.
- Feucht et al., [Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs](https://arxiv.org/abs/2406.20086)
  (2024): in multi-token words and named entities, information about previous and current
  tokens is "rapidly forgotten in early layers".
- Ghandeharioun et al., [Patchscopes](https://arxiv.org/abs/2401.06102) (ICML 2024):
  verbalization depends on the target layer and prompt.

## Open questions

- Does patching a band vector into an *earlier* layer of the identity prompt let the model
  name it? See [P-009](../problems/P-009-verbalization-prompts.md).
- Is the band's identity code shared across the atlas models at the same relative depth?
- Which layers do the re-encoding between layers 2 and 12, where unseen-type accuracy falls
  from 80% to 14%?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original, 2026-12-11 |
