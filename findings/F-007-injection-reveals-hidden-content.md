# F-007: Injected vectors steer behaviour at depths where every static readout fails

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), sections "Injecting composed vectors" and "Composition and injection across depth"; across models: [EXP-004](../experiments/EXP-004-atlas/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10 (layer 0); depth sweep 2026-12-11 |

## Claim

*Measured.* A composed concept vector replaces the residual at a placeholder in a prompt.
The continuation is then compared with the same prompt containing only the placeholder.
This shows content that static readouts miss:

- **Layer 0.** "Paris − France + Italy" reads as *Italy* to both nearest-token decoding
  and verbalization. Injected into "I flew to {} and visited", the model continues "the
  Vatican… the Col[osseum]": it behaves as *Rome*.
- **Deeper layers.** From layer 4, nearest-token readouts of both composed vectors are
  noise (cosine ≤ 0.14), and the logit lens shows punctuation.
  - The model still verbalizes the vectors correctly through layer 16.
  - For "king − man + woman", the injected continuation stays steered even at layers 20
    and 24, after verbalization has failed. At layer 16 it differs from the baseline only
    in the pronoun: "…a member of the royal family. **She** was" instead of
    "…**He** was".
  - For "Paris − France + Italy", steering toward Rome lasts through layer 12, and the
    continuation returns to the baseline's "1000 people" from layer 16.

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md). Above layer 0, each
concept is the last-token residual of "The word <concept>".

**Layer 0, three concepts, compared with the placeholder baseline:**

| vector | prompt | with vector | placeholder only |
|---|---|---|---|
| king − man + woman | The {} wore a golden crown and | a golden crown of jewels, and was a queen of the | was a member of the royal family. He was a skilled |
| Paris − France + Italy | I flew to {} and visited | the Vatican. I was amazed by the grandeur of the Col | 1000 people. Then, I went to |
| ocean | My favourite place is the {} because | it's so peaceful and serene. I love the way the | it is the only one that is not a number.<\|im_end\|> |

**Across depth:**

| expression | layer | nearest token (cosine) | verbalized | injected continuation |
|---|---:|---|---|---|
| king − man + woman | 0 | queen (0.72) | queen | a golden crown of jewels, and was a queen |
| king − man + woman | 4 | sounding (0.13) | queen | a golden crown of jewels, and was a queen |
| king − man + woman | 8 | 据 (0.12) | queen | a golden crown was placed on her head. She |
| king − man + woman | 12 | � (0.12) | queen | a golden crown was placed on her head. She |
| king − man + woman | 16 | � (0.14) | queen | was a member of the royal family. She was |
| king − man + woman | 20 | � (0.12) | hello | was a queen. She was the queen of the |
| king − man + woman | 24 | 的 (0.13) | x | was a member of the royal family. She was |
| Paris − France + Italy | 0 | Italy (0.61) | Italy | the Vatican. I was amazed by the grandeur of |
| Paris − France + Italy | 4 | /' (0.12) | Italy | the Vatican. I was amazed by the grandeur of |
| Paris − France + Italy | 8 | � (0.13) | Italy | the famous Piazza del Popolo. I was |
| Paris − France + Italy | 12 | 化 (0.13) | Italy | the famous Piazza del Popolo. I was |
| Paris − France + Italy | 16 | 化 (0.13) | Italy | 1000 people.  The |
| Paris − France + Italy | 20 | python (0.12) | hello | 1000 people.  The |
| Paris − France + Italy | 24 | � (0.11) | x | 1000 people.  The |

Line breaks in continuations are shown as spaces. `<|im_end|>` is the model's
end-of-turn token.

"hello" and "x" are words from the verbalization prompt itself: the model falls back on
the prompt when the vector no longer reads as a token. (The Piazza del Popolo is in Rome.)

## Across models

*Measured* in [EXP-004](../experiments/EXP-004-atlas/README.md). The sweep covers 10
evenly spaced layers per model, and steering is scored with fixed keyword lists (see that
experiment's rules). Depths are relative (layer ÷ number of layers).

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| `king − man + woman`: deepest "queen" verbalization | 0.60 | 0.50 | 0.29 | 0.21 |
| … deepest steering toward female words | 0.80 | 0.69 | 0.79 | 0.29 |
| … depths steered (of 10) | 9 | 8 | 7 | 2 |
| `Paris − France + Italy`: depths steered toward Rome (of 10) | 4 | 4 | 4 | 1 |
| … deepest | 0.50 | 0.59 | 0.58 | 0.21 |
| … ever verbalized as "Rome" | no | no | no | no |

- **Steering outlasts verbalization in three of four models.** In SmolLM2-360M the
  composed vector is verbalized as "queen" at one depth only (0.50). It reads as "king" at
  the six shallower depths and as words from the prompt deeper, yet it steers toward "she"
  at eight.
- **Qwen3-0.6B steers weakly**, at two of ten depths.
- **"Reads as Italy, behaves as Rome" generalizes.** The `Paris − France + Italy` vector is
  never verbalized as Rome, yet it steers toward the Vatican, the Colosseum or "the city of
  Rome" at some depth in all four models.
- **The layer-0 result is specific to SmolLM2-135M.** Other models' layer-0 injections go
  to Florence's Uffizi Gallery (SmolLM2-360M), "the famous 500 year old Col…" (Qwen2.5, cut
  off by the token limit) or "the famous landmarks" (Qwen3).

## Interpretation

*Interpreted.* Behaviour is a more sensitive readout than any static projection. A vector
can carry usable content, such as "royal, female" or "Rome", long after it stops resembling
any token. Its effect can even outlast the model's ability to name it.

Communicating in neuralese therefore needs to be evaluated by what the receiver *does*,
not by how a vector decodes. That is the spirit of Andreas et al.'s belief-matching
criterion.

## Limitations

- Two expressions in the depth sweep and three at layer 0, each with one prompt, greedy
  decoding only, on four models. This is an existence proof, not an effect size.
- Injection *replaces* the residual at one position. Norm-matched addition or scaled
  steering may behave differently.
- "Steered" is judged by reading the text here, and by fixed keyword lists in EXP-004,
  which miss some steering (for example "a white dress"). A quantitative measure is still
  needed, for example the change in log-probability of target words against the
  baseline.

## Related work

*Cited.*

- Andreas, Dragan & Klein, [Translating Neuralese](https://aclanthology.org/P17-1022/) (ACL 2017).
- Turner et al., [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248).
- Karvonen et al., [Activation Oracles](https://arxiv.org/abs/2512.15674) inject with
  norm-matched addition rather than replacement.
- Lindsey, [Emergent Introspective Awareness in Large Language Models](https://transformer-circuits.pub/2025/introspection/index.html) (2025).

## Open questions

- Turn steering into a number: log-probability shift of target words versus baseline,
  over many concepts and prompts. See [P-011](../problems/P-011-neuralese-dictionary.md).
- Why does one concept's effect outlast its verbalization while the other's fades first?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Layer 0: original, identical rerun 2026-12-11. Depth sweep: original 2026-12-11 |
