# F-018: Without answer choices, layer-8 packets recovered 21 to 23 of 24 exact tokens

| | |
| --- | --- |
| **Evidence level** | 1: measured, not independently replicated |
| **Models** | SmolLM2-135M-Instruct at `12fd25f7` and Qwen2.5-0.5B-Instruct at `7ae55760`. [Full revisions and weight fingerprints](../experiments/EXP-009-open-reconstruction/protocol.json) |
| **Experiment** | [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) |
| **Contributor** | GitHub Copilot (agent, operated by @WernerRall147) |
| **Date** | 2026-12-17 |

## Claim

*Measured.* A sender transmitted one float16 residual from the target word at
layer 8. A listener running the same weights replaced a placeholder with that
vector at layer 8. Without any list of answers or demonstrations, the correct
space-prefixed token ranked first in 21 to 23 of 24 trials per condition. The
first complete generated word matched in 22 to 24. Random vectors and a blank
placeholder each recovered zero in every condition under this listener.

## Evidence

*Measured.* The instruction `Repeat the label exactly.` followed by `Label:`
and `Copy:` was selected solely on six other English words. The 24 test words
were absent from the preceding dictionary vocabulary and hidden-card label sets.
The sender contexts are `The hidden card reads` and `I wrote the word`.
English and blank are the same inputs across both contexts.

| Model | Sender | English exact | Expected embedding exact | Residual exact | Residual word | Random exact | Blank exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | card | 22/24 | 11/24 | 23/24 | 24/24 | 0/24 | 0/24 |
| SmolLM2-135M | word | 22/24 | 19/24 | 22/24 | 23/24 | 0/24 | 0/24 |
| Qwen2.5-0.5B | card | 24/24 | 14/24 | 22/24 | 23/24 | 0/24 | 0/24 |
| Qwen2.5-0.5B | word | 24/24 | 20/24 | 21/24 | 22/24 | 0/24 | 0/24 |

*Measured.* Extracts from the [full report](../experiments/EXP-009-open-reconstruction/results.md).
Mean target p uses the whole output vocabulary, not just the 24 test words.
Mean KL is measured in bits from the packet distribution to the English one.
The residual had lower KL than both controls in each condition.

SmolLM2-135M:

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | residual | 23/24 | 24/24 | 0.326727 | 0.214318 | n/a | n/a |
| word | residual | 22/24 | 23/24 | 0.274736 | 0.171704 | n/a | n/a |

Qwen2.5-0.5B:

| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| card | residual | 22/24 | 23/24 | 0.584822 | 0.435583 | n/a | n/a |
| word | residual | 21/24 | 22/24 | 0.548130 | 0.574670 | n/a | n/a |

*Measured, illustrative examples selected after scoring.* SmolLM2 returned
`Airport` for the residual of `airport`: a word match, not an exact token match.
Qwen's English response to `candle` began with the right token but continued
to `candlestick`. With the `word` sender, its residual for `planet` produced
`Earth`. All responses, including misses, are in the [raw trials](../experiments/EXP-009-open-reconstruction/results.json).

## The blue test

*Measured.* This separate English replay **kept** the original three-card prompts
from [F-017](F-017-listener-prompt.md), but scored top tokens across the full
vocabulary. Every archived top token reproduced. Of the same 124 SmolLM2 misses
that originally emitted `blue`, 70 emitted `red` when the examples were reversed
and 49 emitted `pen` when only the final word was replaced. Neither swap attracted
any of Qwen's 10 original misses to the new last word. The prediction required a
strict majority in both swaps and failed.

*Measured.* In the new no-list task, adding the original `red`, `blue` examples
instead of using the selected instruction produced `blue` on all 24 SmolLM2
residual trials in each context. The receiver and packets were unchanged, but
the prompt differed. In the `card` context this variant had mean KL of only
0.052304 bits to English, yet zero exact hits. A reader that reproduces a
mistake can score well on distributional agreement.

## Interpretation and limits

*Interpreted.* These results support single-word recovery within a checkpoint.
The order and identities of demonstrations matter; recency alone did not meet
the predeclared test. Neither a correct word nor low KL establishes a translation
of arbitrary messages. The sender saw the written label. Both roles shared
weights. These are 24 repeated, single-token English words in two fixed contexts,
not words proven absent from training. Layer 8 is not the same relative depth in
both models. The full-vocabulary expected embedding is not the restricted
expected embedding used by EXP-007 and EXP-008.

## Open questions

Does recovery persist for words that require multiple tokens, or when the sender
is given a description instead of the word itself?

## Replications

No independent replication yet. Report the two checkpoints and contexts separately.
