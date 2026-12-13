# F-015: Word vectors stop working in the illegible band: behaviour reads them a little deeper than verbalization, then both fail

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-006](../experiments/EXP-006-dictionary/README.md), sections "Writing and reading single words, by depth", "The deepest layer at which each reader still names the word" and "Random vectors" of [`results.md`](../experiments/EXP-006-dictionary/results.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-13 |

## Claim

*Measured.* The 30 context-averaged word vectors of
[F-014](F-014-dictionary-words-steer-like-the-word.md) were built at every second layer
(0–30). Each was injected in place of a placeholder at its own layer in 20 sentences, and
read back three ways, each choosing among the same 100 candidate words:

1. **Through layer 16, behaviour and self-verbalization both name every word.**
   - *Behaviour:* the written word that behaves most like the vector is the headword.
   - *Self-verbalization:* asked to repeat the vector, the model says the word.
   - *Geometry:* the nearest input embedding names 7–13% at layers 2–16.
2. **Both collapse in the illegible band**
   ([F-005](F-005-self-verbalization-outlasts-projection.md)). Behaviour falls from 100%
   (layer 16) to 80%, 40% and 3% at layers 18, 20 and 22; verbalization to 73%, 10% and 0%.
3. **Behaviour lasts a little longer.** Its top-5 still contains the headword for 90% of
   words at layer 20 and 57% at layer 22. Word by word, behaviour names the word at a
   deeper layer than verbalization for 16 of 30 words, the same layer for 8, and a
   shallower one for 6.
4. **From layer 24, a word vector does nothing word-like.**
   - Fidelity to the written word falls from 0.69 (layer 16) to 0.52 (20), 0.12 (24) and
     0.00 (28).
   - Every vector behaves most like the candidate *letter*. That is also what random vectors
     and the bare placeholder " x" behave like.
5. **Some specific push remains a little longer.** The concept's own target words still
   rise more than any other concept's for 23 of 30 words at layer 24, though the mean lift
   is only +0.96 bits there, against +4.61 at layer 16.
6. **Geometry recovers at the top.** The nearest input embedding names 20–27% of words at
   layers 24–30, more than in the middle of the model.

## Evidence

From [`results.md`](../experiments/EXP-006-dictionary/results.md), means over 30 words.
Chance is 1% for top 1 and 5% for top 5.

| layer | fidelity | random-vector fidelity | behaviour, top 1 | behaviour, top 5 | verbalized | nearest embedding | own targets rise most | mean lift (bits) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.86 | 0.25 | 100% | 100% | 100% | 7% | 97% | +5.17 |
| 16 | 0.69 | 0.20 | 100% | 100% | 100% | 7% | 97% | +4.61 |
| 18 | 0.61 | −0.01 | 80% | 100% | 73% | 3% | 93% | +4.33 |
| 20 | 0.52 | 0.16 | 40% | 90% | 10% | 7% | 90% | +3.98 |
| 22 | 0.35 | 0.07 | 3% | 57% | 0% | 13% | 93% | +3.12 |
| 24 | 0.12 | 0.03 | 0% | 7% | 0% | 27% | 77% | +0.96 |
| 26 | 0.05 | −0.01 | 0% | 7% | 0% | 20% | 77% | +0.73 |
| 28 | 0.00 | −0.01 | 0% | 0% | 0% | 27% | 40% | +0.06 |

What the vectors behave most like, for a few of the words:

| word | layer 16 | layer 20 | layer 24 |
|---|---|---|---|
| ocean | ocean | cloud | letter |
| moon | moon | star | letter |
| bread | bread | egg | letter |
| garden | garden | tree | letter |
| fire | fire | fire | letter |

## Interpretation

*Interpreted.* The band at layers 18–23 is where a word's state stops being usable as that
word, and not only where our readouts fail. The model itself, asked through its own
behaviour, cannot read a band vector in a new sentence any better than it can verbalize
it. Behaviour is the more sensitive reader by about one step: at layer 20 the vectors
still behave like their word, or a close neighbour (ocean → cloud, moon → star), when
verbalization has stopped naming them.

Two explanations fit. They are not separated here:

- **Content.** By layer 20 the averaged state has moved from "this word" toward "what
  comes after this word in its carrier contexts", the forming prediction of
  [F-012](F-012-linear-shortcut-reads-early.md).
- **Reach.** A vector injected after layer *l* can affect the end of the sentence only
  through the 30 − *l* layers that remain. At layer 24 that is six layers, and at layer 30
  none: there, injection provably changes nothing. A linear probe still finds token
  identity in the band ([F-013](F-013-identity-linearly-decodable-in-illegible-band.md)),
  so the information is there; the model may simply have no layers left that read it.

The *letter* attractor shows what "nothing" looks like. The placeholder " x" reads to the
model as a variable ("The x and y values are the coordinates…"), and among 100 nouns
*letter* is its nearest written word. A vector that decodes to *letter* carries no usable
word.

The rise of the nearest embedding at layers 24–30 is probably the tied unembedding at
work: there the state aligns with the predicted next token, and a word that was just
mentioned is often predicted again. That is an interpretation, untested here.

## Limitations

- One model and one construction. Single-context vectors collapse at the same depth, but
  other constructions, such as contrastive ones, were not tried.
- Injection at the vector's own layer only. Injecting a deep vector into an earlier layer
  is the obvious test of the reach explanation, and was not run.
- Next-token behaviour in 20 templates; 100 candidates, many of them close neighbours.
- The comparison with F-005 is indirect. Here the vectors are averaged over contexts, and
  they are verbalized deeper (73% at layer 18) than EXP-001's single token states (6%).

## Related work

*Cited.*

- Ghandeharioun et al., [Patchscopes](https://arxiv.org/abs/2401.06102) (ICML 2024):
  readability depends on the source and target layers of a patch.
- Andreas et al., [Translating Neuralese](https://aclanthology.org/P17-1022/) (2017):
  reading a message by what it does to a listener.

## Open questions

- Does a band vector become readable when injected into an *earlier* layer of the
  sentence? That would separate reach from content
  ([P-009](../problems/P-009-verbalization-prompts.md)).
- Does the collapse sit at the same relative depth in the atlas models
  ([F-011](F-011-atlas-patterns-generalize.md))?
- Would behaviour over longer continuations read deeper than the next token?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original: two runs, 2026-12-12 and 2026-12-13, identical apart from the specificity tie fix |
