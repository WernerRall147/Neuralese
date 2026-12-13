# F-014: Context-averaged word vectors work as neuralese words: 88 of 90 dictionary entries steer like their gloss

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-006](../experiments/EXP-006-dictionary/README.md), sections "Dictionary entries" and "Writing and reading single words, by depth" of [`results.md`](../experiments/EXP-006-dictionary/results.md) |
| **Data** | [`dictionary/smollm2-135m.json`](../dictionary/smollm2-135m.json), the Neuralese Dictionary version 0 |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-13 |

## Claim

*Measured.* For 30 pre-registered words (24 concrete, 6 abstract), a vector is built as the
word's residual state after layer *l*, averaged over 8 carrier contexts. It replaces the
placeholder " x" in 20 sentences.

1. **Every entry steers.** At layers 0, 8 and 16, all 90 vectors raise their word's target
   words, by +2.5 to +6.8 bits, more than each of 10 random vectors of the same norm.
   z-scores range from 4.5 to 41.9.
2. **88 of 90 are specific.** These raise their own target words more than those of any
   of the other 29 concepts. The two exceptions are *time* at layer 0, which raises
   coffee's targets more, and *tree* at layer 16, which raises garden's.
3. **They behave like the word.** Fidelity to the written word averages 1.00 at layer 0
   (exactly the embedding), 0.93 at layer 8 (range 0.81–0.95) and 0.69 at layer 16
   (0.53–0.74). Random vectors of the same norm reach 0.32, 0.31 and 0.17.
4. **They translate back by behaviour.** Among 100 candidate words, the written word whose
   behaviour is closest to the vector's is the headword for all 90 entries.
5. **Averaging over contexts helps.** Taken from a single context ("The word …"), the
   vector has lower fidelity at every layer from 2 to 18, by 0.02–0.10. Behavioural
   decoding falls to 90% at layer 16, where the averaged vectors decode 100%.
6. **Averaged vectors can outdo the word itself.** At layer 8, 27 of 30 vectors raise
   their targets more than writing the word does: +5.17 against +4.96 bits on average.

Abstract words behave much like concrete ones here: 17 of their 18 entries are validated, and
the 18th is *time* at layer 0, which is partial.

## Evidence

From [`results.md`](../experiments/EXP-006-dictionary/results.md):

| layer | validated | partial | failed | z (min–max) | fidelity (mean) | random-vector fidelity |
|---:|---:|---:|---:|---|---:|---:|
| 0 | 29 | 1 | 0 | 4.5–21.5 | 1.00 | 0.32 |
| 8 | 30 | 0 | 0 | 6.9–23.6 | 0.93 | 0.31 |
| 16 | 29 | 1 | 0 | 7.7–41.9 | 0.69 | 0.17 |

Spoken with `neuralese-lab dictionary say` (greedy decoding; the first three sentences
tried, unselected):

| word, layer | "…" + continuation, with the vector | with the placeholder only |
|---|---|---|
| king, 8 | Everyone bowed when the {} entered and **the king bowed when the king entered.** | …and the y entered. The x and y values are the coordinates… |
| winter, 16 | I could not stop thinking about the {} and **spring. I was thinking about the spring…** | …and y axes. I was thinking about how I could use them to create a graph |
| ocean, 8 | We sailed across the {} for days and **nights, searching for the lost city.** | …and nights, and finally, we reached the island of Madagascar. |

## Interpretation

*Interpreted.* Through the first half of the model, a word's residual state can be lifted
out of its contexts, averaged, and put into a new sentence, and the model reads it as that
word. This is the most direct sense in which a dictionary of neuralese is possible: the
entries are portable within one model, and their meaning is checked by what the model does
with them, not by what they look like. The nearest input embedding names only 7% of these
vectors at layers 8 and 16 ([F-015](F-015-word-vectors-stop-working-in-the-band.md)), so
geometry alone would have missed them.

Averaging dilutes what each carrier context adds. That may be why averaged vectors raise
their targets more than the word in a sentence does: they carry the word's typical
associations without the particulars of any one sentence. That is a hypothesis, not
tested here.

## Limitations

- One model, one contributor, and one construction of target words. The targets are
  people's guesses at what a meaning predicts, fixed before the run.
- The placeholder " x" is not neutral: the model treats it as a variable, which sets a
  floor of 0.2–0.3 fidelity for any non-variable vector.
- Next-token behaviour at the end of 20 English templates. Longer continuations are only
  illustrated, not measured.
- The pre-registered dictionary layers (0, 8, 16) all lie before the illegible band, which
  makes these entries comparatively easy. See
  [F-015](F-015-word-vectors-stop-working-in-the-band.md) for deeper layers.
- Single-token nouns only.

## Related work

*Cited.*

- Turner et al., [ActAdd](https://arxiv.org/abs/2308.10248): steering with vectors computed
  from prompts, without optimization.
- Lindsey, [Emergent Introspective Awareness](https://transformer-circuits.pub/2025/introspection/index.html)
  (2025): concept vectors from contrastive prompts, injected to test what models notice.
- Andreas et al., [Translating Neuralese](https://aclanthology.org/P17-1022/) (2017):
  translating by matching what messages make a listener believe or do. Behavioural
  decoding here is a single-model, next-token version of that idea.

## Open questions

- Do the same entries work in the atlas models
  ([P-008](../problems/P-008-neuralese-atlas.md)), and do they survive
  cross-model translation ([P-004](../problems/P-004-cross-model-packets.md))?
- Can several dictionary words be sent together as a message
  ([P-005](../problems/P-005-latent-agent-messages.md))?
- Would a neutral placeholder, or contrastive constructions, make fidelity more
  informative?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original: two runs, 2026-12-12 and 2026-12-13, with identical entries |

Check any entry yourself with `neuralese-lab dictionary verify WORD`.
