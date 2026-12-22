# EXP-013: Can a written-name vector pass through the same intervention?

| | |
| --- | --- |
| **Question** | Does a state taken directly from the word `compass` elicit `navigation` when injected at the frozen receiver's answer colon? |
| **Model** | Qwen2.5-0.5B-Instruct at `7ae55760`. [Full revision and weights](../EXP-010-derived-concepts/protocol.json) |
| **Methods** | Two source positions crossed with two receiver positions, fresh caches, positive and negative controls |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Status** | Complete. [Inputs and hashes](protocol.json), [report](results.md), [raw trials](results.json), [F-022](../../findings/F-022-injection-control.md). Follow-up to [F-021](../../findings/F-021-use-calibration.md) |

## Results

*Measured.* The written-word prediction **failed**. Replacing the receiver's
answer colon with the state at `compass` gave the literal text `. (empty)`
at the start of the response. Across eight objects, no word state elicited
an accepted use. The separate colon-to-answer control **passed**: `navigation`
for compass and 4/8 accepted uses overall, including 2/8 exact canonical words.
Each negative control scored 0/8. Neither source yielded an accepted use at
the earlier receiver position. For compass all four float32 comparisons gave
the same token IDs as their float16 packets.

*Interpreted.* The receiver can use some pre-answer states at this site, but
that does not mean it can compute a use from an arbitrary object state. The
positive control includes the use cue in the source context.

## Reproduce

From a Git checkout with Python 3.11 or later:

```sh
python -m pip install -e ".[local]"
python experiments/EXP-013-injection-control/run.py --output-dir ../exp013-replication
```

Use `--offline` with the pinned Qwen checkpoint cached. The first online run
needs about 1 GB of weights. The [runner](run.py) refuses existing outputs or
changed EXP-012 records. The JSON stores one real and one matched random wire
per object and source, reused at both sites, plus the two self packets. Each
`swapped_from` is a zero-based index into `trials`. To audit the committed run
without weights or optional dependencies:

```sh
python -B -S -m unittest discover -s tests -p test_injection_control.py
```

*Measured.* The design was published at `fe36f98`. The run at `448e898` took
136.453 seconds including the cached load on a 16-logical-CPU AMD machine
with eight BLAS threads. It reproduced all eight direct written continuations
and the blank IDs from EXP-012 before the interventions.

## Predictions

1. **Primary: word to answer.** The state of the written object word at
   layer 16 will elicit its use at the final answer colon in the same frozen
   Qwen receiver as EXP-012. Require `navigation` first for `compass`, no
   negative control giving `navigation` for that object, and more accepted
   leading uses across eight objects than **each** negative control. Ties fail.
2. **Positive control: colon to answer.** Apply the identical rule separately
   to a state taken from the final colon of the fully written use prompt.
   This tests whether a state already conditioned on the task can be read at
   the same position. It cannot rescue the word test. The other two cells and
   unrounded comparisons are diagnostics. No selection after scoring.

## Frozen inputs

Verify the LF SHA-256 of the [written freeze](../EXP-012-use-calibration/calibration.json)
and [EXP-012 replay](../EXP-012-use-calibration/results.json) from `ae55036`.
Use only the qualified `activity` receiver. SmolLM2 did not qualify. Leave the
demonstrations, placeholder, prompt, tokenizer, weights, layer and decoding
untouched. Use all eight object names and their previously fixed use keys and
related phrases in file order. There is **one trial per object per cell**, not
two independent trials for an identical name. The prior outcomes were known.

## Protocol

1. Render the frozen template with the written object in place of `unknown`.
   The only text that varies is the name. Capture two pre-answer residuals in
   one causal pass with `collect=True, logits=None`. **Word** is the last token
   of the written name, before `. Used for:`. Determine it by checking that the
   tokenized prefix ending in the name matches the full input. This is index
   71 for `compass`, 72 for the two-token `toothbrush`. **Colon** is the final
   token of the full prompt, respectively 75 or 76. No generated name, use
   token, answer embedding, distribution, trial metadata or cache is sent.
2. Serialize each source separately as one unannotated float16 `NL1:` packet.
   Give a fresh same-checkpoint receiver the fixed template ending in
   `Item: unknown. Used for:`. For each wire separately replace only layer 16
   at **answer** (final colon, zero-based 75) or **description** (the earlier
   `unknown`, 71). Both sites receive the same bytes. Never patch both sites
   at once. The earlier site cannot rewrite the lower-layer context or the
   earlier keys and values. For the split name the written source is one
   position longer; retain and flag it.
3. Negative controls: **blank** unmodified receiver; **self** its own state
   round-tripped through float16 at the destination; **random** a Gaussian
   direction matched to the source norm before rounding via `random_vectors`,
   seed 10013 + 2 times zero-based object index + source index (word 0, colon 1);
   **swapped** the next object's real packet cyclically within the same group
   of four. Score the donor's recorded response at the same source and site
   against the recipient's key. Reuse blank and self outcomes across objects.
4. Repeat the unpatched written-name and blank calls and require their greedy
   token IDs to match EXP-012 before interpreting a result. For compass only,
   repeat all four real replacements directly with the original float32
   states to check rounding. Do not replace the primary float16 result.
5. Decode greedily over the whole vocabulary up to EOS or 12 tokens. Reuse
   EXP-011's first-line complete ASCII words and EXP-012's scoring. Strict =
   canonical use first, accepted = starts with that use or a fixed related
   phrase. Count correct object names first and exact agreement with the
   written first word separately. Report accepted packet hits among written
   successes, with empty denominators as `n/a`. Record first-step log
   probabilities and ranks for the eight space-prefixed use tokens offline.
   Ranking does not count as generation. Preserve all failures and wire bytes.

## Interpretation limits

A successful colon control can transfer a forming use prediction without
showing that the receiver can compute a use from an object state. A failed
word intervention could reflect the mismatch between token roles, missing
context, layer choice or the replacement itself. Even two failures would not
show that use information is absent from the original clue vector. This is
one shared-weight checkpoint, not cross-model translation or replication.
