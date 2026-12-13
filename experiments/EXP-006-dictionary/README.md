# EXP-006: The Neuralese Dictionary, version 0

| | |
|---|---|
| **Question** | Can single words be written as residual vectors that a model treats as the word, with behavioural evidence for each one ([P-011](../../problems/P-011-neuralese-dictionary.md))? How deep in the model does this keep working, and how do geometry, self-verbalization and behaviour compare as ways to read such vectors back? |
| **Model** | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) @ `12fd25f7`, 30 layers, d_model 576 |
| **Methods** | Context-averaged word vectors injected in place of a placeholder in 20 sentences; target-word lift against random vectors of the same norm; specificity across 30 meanings; fidelity to the written word; behavioural decoding among 100 candidates, compared with the nearest input embedding and an identity Patchscope |
| **Pre-registration** | [`protocol.json`](protocol.json): concepts, target words, templates, carriers, layers, controls and status rules, fixed before the main run. The results record its SHA-256 |
| **Outputs** | The dictionary itself, [`dictionary/smollm2-135m.json`](../../dictionary/smollm2-135m.json); raw tables in [`results.md`](results.md); every measurement in [`results.json`](results.json) |
| **Supports** | [F-014](../../findings/F-014-dictionary-words-steer-like-the-word.md), [F-015](../../findings/F-015-word-vectors-stop-working-in-the-band.md) |
| **Contributors** | @WernerRall147 with GitHub Copilot (agent) |
| **Status** | Complete |

## Protocol

1. **Words.** 30 headwords: 24 concrete nouns and 6 abstract ones (love, freedom, war,
   time, danger, truth). Each has a gloss and 6–8 target words that its meaning predicts,
   for example ocean → water, waves, sea, beach, fish, salt, deep, ships. No target word
   belongs to two concepts. Six targets are more than one token for this model and were
   dropped by rule: leash, puddles, gallop, hooves, mug and espresso.
2. **Writing a word as a vector.** The headword's residual state after layer *l*, averaged
   over 8 carrier contexts ("The word ocean", "I saw the ocean", "Topic: ocean", …): the
   *context-mean* construction. For comparison, the *single-prompt* construction takes
   the state from "The word ocean" alone, as `neuralese-lab compose` does. At layer 0 both
   are exactly the token embedding.
3. **Behaviour.** 20 templates, four of them few-shot word-association prompts and 16
   ordinary sentences, each with one slot: "I love the {} because it is so", "The {} is full
   of", and so on. In every template the slot holds either the placeholder token " x", the
   placeholder with the vector replacing its residual state at layer *l*, or the written
   word. The measurement is the next-token distribution at the end of the template. Each
   template's text before the slot runs once and is reused from its KV cache. A test
   checks that this matches a full forward pass.
4. **Measures** for a vector, averaged over the 20 templates:
   - **lift:** the change in log₂ probability that the next token is one of the concept's
     target words, against the placeholder (+1 bit = twice as likely);
   - **controls:** the same for 10 random directions scaled to the vector's norm, giving a
     z-score;
   - **specificity:** whether the concept's own target words rise more than any other
     concept's (rank 1 of 30). Ties count against;
   - **fidelity:** 1 − KL(written ‖ vector) / KL(written ‖ placeholder). It is 1 when the
     vector behaves exactly like the written word and 0 when it behaves like the
     placeholder;
   - **behavioural decoding:** the candidate whose written form has the smallest mean KL to
     the vector's behaviour, among 100 candidates: the 30 headwords and 70 distractors,
     several of them close in meaning (sea, snow, queen, hospital, star, …);
   - **nearest input embedding**, by cosine among the same 100 candidates;
   - **verbalization:** EXP-001's identity Patchscope. It counts when the first word the
     model says is the headword.
5. **Dictionary entries** at layers 0, 8 and 16 (from P-011). Each is published as a
   float16 neuralese packet, and its evidence is measured on exactly that vector.
   - **Validated:** the lift beats all 10 random controls with z ≥ 3, and the entry's own
     targets rise most.
   - **Partial:** it steers, but another concept's targets rise more.
   - **Failed:** neither.
6. **Depth sweep.** Both constructions at every second layer, 0–30, read three ways. A
   random-vector baseline uses 10 directions per layer at the concepts' mean norm.

A technical pilot on two words outside the final list (piano, river) checked timing and an
invariant: at layer 0 the vector is the embedding, so it must behave exactly like the
written word (KL 0). The protocol was frozen after the pilot. After the first full run, a
reporting bug was fixed and everything was rerun: tied lifts counted as specific. At
layer 30 every lift is exactly 0 and the first run reported 100% specificity there. The
committed outputs are from the second run, and nothing else changed.

## Run it

```sh
pip install -e ".[local]"
python experiments/EXP-006-dictionary/run.py --json experiments/EXP-006-dictionary/results.json --dictionary dictionary/smollm2-135m.json > experiments/EXP-006-dictionary/results.md
```

About 20–23 minutes on an 8-core laptop CPU with the default 4 worker processes × 2 BLAS
threads. Progress goes to stderr.
- `--workers` and `--threads` set the parallelism; the results do not depend on them.
- `--layers 0,8,16` runs a shorter sweep.
- `--concepts my-words.json` runs the same protocol on your own words (same format as the
  `concepts` list in `protocol.json`).

To check single entries instead, use `neuralese-lab dictionary verify WORD`.

## Results

**The dictionary.** At layers 0, 8 and 16, all 90 entries steer: every lift beats all 10
random vectors of the same norm, with z from 4.5 to 41.9. 88 are validated. Two are
partial: *time* at layer 0, where coffee's targets (cup, morning, …) rise more, and *tree*
at layer 16, where garden's do. None failed. Fidelity averages 1.00 at layer 0, 0.93 at
layer 8 (0.81–0.95) and 0.69 at layer 16 (0.53–0.74), against 0.32, 0.31 and 0.17 for the
random controls.

**How deep a word can go**, means over the 30 words (from [`results.md`](results.md)):

| layer | fidelity | single-prompt fidelity | random fidelity | read by behaviour (top 1 of 100) | by behaviour, top 5 | verbalized | nearest embedding |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.00 | 1.00 | 0.33 | 100% | 100% | 100% | 100% |
| 8 | 0.93 | 0.89 | 0.26 | 100% | 100% | 100% | 7% |
| 16 | 0.69 | 0.63 | 0.20 | 100% | 100% | 100% | 7% |
| 18 | 0.61 | 0.59 | −0.01 | 80% | 100% | 73% | 3% |
| 20 | 0.52 | 0.52 | 0.16 | 40% | 90% | 10% | 7% |
| 22 | 0.35 | 0.37 | 0.07 | 3% | 57% | 0% | 13% |
| 24 | 0.12 | 0.13 | 0.03 | 0% | 7% | 0% | 27% |
| 28 | 0.00 | 0.00 | −0.01 | 0% | 0% | 0% | 27% |

- Through layer 16, behaviour and verbalization both name every word, while the nearest
  input embedding names 7%.
- Both collapse in the illegible band
  ([F-005](../../findings/F-005-self-verbalization-outlasts-projection.md)). Behaviour lasts
  a little longer: 40% against 10% at layer 20, and 57% top-5 at layer 22. Word by word,
  behaviour reads deeper than verbalization for 16 of the 30 words, as deep for 8, and less
  deep for 6.
- From layer 24, every vector behaves most like *letter*, which is also what the
  placeholder " x" alone behaves like. At layer 30, injecting at the slot changes nothing
  at all.
- Averaging over 8 contexts beats a single context at layers 2–18. The fidelity advantage
  is 0.02–0.10. At layer 16, behaviour decodes 100% against 90%. From layer 20 the
  advantage disappears: 40% against 60% at layer 20.
- At layer 8, 27 of 30 vectors raise their target words more than writing the word does
  (mean +5.17 against +4.96 bits).

**The expectations** registered in `protocol.json`:

1. Layer 0 behaves exactly like the written word: confirmed, fidelity 1.00 for every
   word. This checks the method.
2. Fidelity falls with depth: confirmed. The second half of this expectation is not
   supported as stated: "behavioural decoding stays above chance deeper than
   nearest-embedding decoding". Behaviour names every word through layer 16, where the
   nearest embedding names 7%, but behaviour falls to 0% from layer 24. The nearest
   embedding stays above chance at every layer and rises to 20–27% at layers 24–30.
3. Context-mean beats single-prompt at layers above 0: confirmed for layers 2–18, not
   from layer 20.

**Speaking the words**, with `neuralese-lab dictionary say`, greedy continuations of three
sentences. These three were the first tried and are shown unselected; they illustrate
the measurements rather than adding to them.

| word, layer | sentence | with the vector | placeholder " x" only | word written |
|---|---|---|---|---|
| king, 8 | Everyone bowed when the {} entered and | the king bowed when the king entered. The king then asked the | the y entered. The x and y values are the coordinates of the | asked, "Who is this man, and what is his name?" |
| winter, 16 | I could not stop thinking about the {} and | spring. I was thinking about the spring and how it would help me to keep | y axes. I was thinking about how I could use them to create a graph | the snow. It's been a long time since I've seen the sun rise |
| ocean, 8 | We sailed across the {} for days and | nights, searching for the lost city. They found it, but it was buried | nights, and finally, we reached the island of Madagascar. We were amazed by | days, and finally arrived in England. I was amazed by the beauty |

## Caveats

- **Baseline.** The placeholder " x" is not neutral: the model reads it as a variable. So
  random vectors already reach a fidelity of 0.2–0.3, simply by not looking like a
  variable. Compare entries with the random floor, not with 0.
- **Next token only.** Behaviour is the next-token distribution at the end of 20 English
  templates. Longer continuations, other languages and other sentence frames are
  untested.
- **Targets are chosen by people.** They can be biased toward easy words. The protocol
  fixed them before the run, and six were dropped by the single-token rule.
- **Easy entries.** The pre-registered dictionary layers (0, 8, 16) all lie before the
  band. That is why no entry failed; the depth sweep shows where entries would.
- **Late injection.** A vector injected after layer *l* can reach the end of the sentence
  only through layers *l*+1 to 30. This alone may explain part of the collapse at depth,
  independently of what the vector encodes.
- **Scope.** One model, one contributor (evidence level 1), and single-token nouns only.

## Replications

| Who | Hardware | Software | Outcome |
|---|---|---|---|
| @WernerRall147 + Copilot | AMD Ryzen AI 7 PRO 350, Windows | Python 3.11.9, numpy 2.4.6 | Original runs on 2026-12-12 and 2026-12-13 (committed). The second run reproduced every measurement of the first exactly, apart from the layer-30 specificity cells that the tie fix corrected |

Add your row with a pull request or a **Replication** issue. `neuralese-lab dictionary
verify` checks individual entries.
