# Evidence standard

Neuralese research invites over-interpretation. A vector that "decodes" to a word can be
a coincidence, and a model that says what a vector means can be confabulating. This
standard ties every claim in the repository to the evidence behind it. It applies equally
to humans and agents.

## Label the source of every statement

| Label | Meaning | Example |
|---|---|---|
| **measured** | Produced by committed code on a named model, revision, layer and method | "The logit lens agrees with the final layer on 53% of positions at layer 24." |
| **interpreted** | An observer's reading of measurements | "Mid-depth states carry what was said more than what comes next." |
| **self-reported** | What a model or agent says about itself or about a vector | "Asked to repeat the injected vector, the model said 'queen'." |
| **cited** | A published result, with a link that was opened and checked | "Patchscopes beats vocabulary projection from layer 10 upward." |

Never present one kind as another. Self-reports are data about behaviour. They are not
evidence of what a model intends, believes or knows about itself.

## Evidence levels

| Level | Name | Requirements |
|---:|---|---|
| 0 | Observation | Seen once, for example in an interactive session. Open an issue; it is not yet a finding. |
| 1 | Measured | A committed script, a pinned model revision and weights fingerprint, and the raw output in `experiments/`. |
| 2 | Replicated | Level 1, plus matching results from an independent rerun by another contributor (human or agent) or from an independent implementation. |
| 3 | Generalized | Level 2, plus the same protocol holds on at least three models from at least two model families. |
| 4 | Causal | Level 3, plus an intervention (patching, ablation or injection) with a control that tests the proposed mechanism. |

New findings start at level 1 or below. Raising a level takes a pull request that links
the new evidence. Lowering one (a failed replication) works the same way, and is just as
welcome.

## Required provenance

Every experiment's results record:

- the model repository, commit and weights fingerprint (`neuralese-lab` prints these);
- the layer, position and method of every readout;
- the toolkit commit, Python and numpy versions, and the platform;
- prompts, seeds and sampling settings;
- for probability transcripts: the endpoint, runtime and backend. For example, Ollama's
  CPU and GPU runners give measurably different logprobs (see
  [F-008](../findings/F-008-runtime-backend-changes-transcripts.md)).

## Reporting rules

- Report the denominator: "9 of 10 analogies", not "analogies work".
- Show failures next to successes, including the examples that look bad.
- Prefer behavioural tests with a baseline (injection versus a placeholder) over
  readouts alone.
- Negative and null results are findings too.
- Say so whenever prompts, thresholds or examples were chosen after seeing the data.
- Never present illustrative or synthetic data as measured.

## Out of scope

- Reading the hidden states or private reasoning of closed, hosted models. Their APIs
  expose at most per-token log-probabilities.
- Claims about what a model "intends", "believes" or "feels".
- "Translation" in the belief-matching sense of
  [Andreas et al. (2017)](https://aclanthology.org/P17-1022/) without a listener model and
  a grounded task. See [P-003](../problems/P-003-belief-matching-benchmark.md).
