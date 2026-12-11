# Open problems

These are the questions we think matter most, each with a measurable definition of
success. Pick one, say so in its issue (or open one), and start an experiment. Partial
progress, negative results and better problem statements are all welcome.

| ID | Problem | Difficulty | Compute |
|---|---|---|---|
| [P-001](P-001-tuned-lenses.md) | Tuned lenses or linear shortcuts that make early and middle layers readable | Medium | CPU |
| [P-002](P-002-sparse-dictionary.md) | A sparse-autoencoder feature dictionary for SmolLM2-135M | Hard | CPU or small GPU |
| [P-003](P-003-belief-matching-benchmark.md) | A belief-matching translation benchmark: "translating neuralese" in the original sense | Research | CPU |
| [P-004](P-004-cross-model-packets.md) | Translating packets between models | Medium | CPU |
| [P-005](P-005-latent-agent-messages.md) | Reading the messages of agents that talk in vectors | Medium–hard | CPU |
| [P-006](P-006-honest-introspection.md) | Controlled concept-injection detection in small models | Medium | CPU |
| [P-007](P-007-what-logprobs-reveal.md) | What can hosted-API logprobs reveal about internal computation? | Medium | CPU |
| [P-008](P-008-neuralese-atlas.md) | A neuralese atlas: replicate EXP-001 across models and families | Easy–medium | CPU |
| [P-009](P-009-verbalization-prompts.md) | Read the illegible band (layers ~18–23) with better verbalization | Medium | CPU |
| [P-010](P-010-accelerated-hidden-states.md) | Hidden-state access on GPUs and NPUs | Medium | GPU or NPU |
| [P-011](P-011-neuralese-dictionary.md) | The Neuralese Dictionary: concept vectors validated by behaviour | Medium | CPU |
| [P-012](P-012-latent-channel-monitoring.md) | Monitoring latent channels between agents | Medium | CPU |

**New to the project?** Start with [P-008](P-008-neuralese-atlas.md). It needs only the
existing toolkit and a laptop, and every result raises the evidence level of several
findings.

## Proposing a problem

Copy [`TEMPLATE.md`](TEMPLATE.md) to `P-NNN-short-name.md`, add a row above and open a
pull request. A good problem states why it matters, what is already known (with links)
and a success criterion that someone else could check.
