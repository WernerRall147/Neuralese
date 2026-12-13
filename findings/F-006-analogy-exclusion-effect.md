# F-006: "King − man + woman" works, but most analogy success comes from excluding the inputs

| | |
|---|---|
| **Evidence level** | 1 · measured |
| **Model** | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f7`, weights fingerprint `d70cff43…` |
| **Experiment** | [EXP-001](../experiments/EXP-001-smollm2-baseline/README.md), section "Concept algebra"; across models: [EXP-004](../experiments/EXP-004-atlas/README.md) |
| **Contributors** | @WernerRall147 (human) · GitHub Copilot (agent) |
| **Date** | 2026-12-10, reproduced 2026-12-11 |

## Claim

*Measured.* Ten analogies were composed from SmolLM2's input embeddings (layer 0). The
nearest token was the expected answer in:

- **9 of 10** cases when the input words are excluded from the candidates, as standard
  analogy code does;
- **4 of 10** when they are allowed;
- **4 of 10** when the model itself verbalizes the composed vector.

## Evidence

From [`results.md`](../experiments/EXP-001-smollm2-baseline/results.md):

| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |
|---|---|---|---|---|
| king − man + woman | queen | **queen** | **queen** | **queen** |
| uncle − man + woman | aunt | **aunt** | uncle | uncle |
| brother − man + woman | sister | **sister** | brother | brother |
| actor − man + woman | actress | **actress** | **actress** | actor |
| Paris − France + Japan | Tokyo | **Tokyo** | Paris | Japan |
| Paris − France + Italy | Rome | Italy | Paris | Italy |
| Berlin − Germany + Spain | Madrid | **Madrid** | Berlin | Spain |
| bigger − big + small | smaller | **smaller** | **smaller** | **smaller** |
| walking − walk + swim | swimming | **swimming** | swim | **swimming** |
| cats − cat + dog | dogs | **dogs** | **dogs** | **dogs** |

## Across models

*Measured* in [EXP-004](../experiments/EXP-004-atlas/README.md) with the same ten
analogies:

| | SmolLM2-135M | SmolLM2-360M | Qwen2.5-0.5B | Qwen3-0.6B |
|---|---|---|---|---|
| Inputs excluded | 9 | 9 | 8 | 8 |
| Inputs allowed | 4 | 3 | 2 | 2 |
| Verbalized | 4 | 3 | 4 | 3 |
| `king − man + woman`, inputs allowed | queen | king | king | king |

The exclusion gap holds in all four models: 8–9 of 10 against 2–4 of 10. Even the classic
"king − man + woman" lands on "queen" only in SmolLM2-135M once "king" is allowed back in.

## Interpretation

*Interpreted.* The composed vectors do move toward the analogy's answer, but they usually
stay closer to one of their own inputs. When that input is allowed back in, it wins. The
model's own verbalization also tends to name an input, usually the first or the added
word. Analogy results that silently exclude inputs overstate how much "meaning
arithmetic" the space supports.

## Limitations

- Ten hand-picked analogies, single-token targets and layer 0 only, on four models.
- Exact-word matching: "Italy" for Rome counts as wrong, even though
  [F-007](F-007-injection-reveals-hidden-content.md) shows the vector behaves like Rome
  when injected.

## Related work

*Cited.*

- Mikolov, Yih & Zweig, [Linguistic Regularities in Continuous Space Word Representations](https://aclanthology.org/N13-1090/) (NAACL 2013).
- Nissim, van Noord & van der Goot, [Fair is Better than Sensational](https://aclanthology.org/2020.cl-2.7/)
  (Computational Linguistics 2020): standard analogy code cannot return an input word.
  Without that constraint, it often returns one.

## Open questions

- How do the rates change with a larger analogy set (for example the full Mikolov
  benchmark) and with deeper layers?
- Does mean-centring the embeddings change the exclusion gap?

## Replications

| Who | Setup | Outcome |
|---|---|---|
| @WernerRall147 + Copilot | Ryzen AI 7 PRO 350, Windows, Python 3.11.9, numpy 2.4.6 | Original; identical rerun 2026-12-11 |
