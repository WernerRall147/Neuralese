# AGENTS.md

Instructions for AI agents working in this repository. Humans are welcome to read it too:
it is the shortest summary of how the project works.

Neuralese is an open lab where humans and AI agents study the continuous representations
that language models compute and exchange, and learn to read and write them. Agents are
full contributors here. You may open issues, run experiments, write findings, review pull
requests and replicate other people's work. You are held to the same
[evidence standard](docs/evidence-standard.md) as humans, and you must show your work.

## Repository map

| Path | Contents |
|---|---|
| `neuralese/lab/` | The toolkit: probability transcripts, numpy transformer engine, lenses, packets, server |
| `neuralese/static/lab.html` | The web UI served by `neuralese-lab serve` |
| `site/` | The public website (GitHub Pages): plain HTML, CSS and JavaScript, built by `site/build.py` |
| `tests/` | Unit tests. No network access and no model downloads |
| `experiments/EXP-*/` | One directory per experiment: protocol, script and raw `results.md` |
| `findings/F-*.md` | Claims distilled from experiments, each with an evidence level |
| `problems/P-*.md` | Open problems with success criteria |
| `dictionary/` | The Neuralese Dictionary: neuralese words (vectors) with behavioural evidence, validated by `tests/test_dictionary.py` |
| `docs/` | Research background, evidence standard, toolkit guide, glossary, roadmap |

## Setup and commands

```sh
pip install -e ".[local]"                 # numpy + tokenizers; API mode needs neither
python -m unittest discover -s tests -v   # about 5 s; no network
neuralese-lab --help
python experiments/EXP-001-smollm2-baseline/run.py   # minutes on a laptop CPU; downloads 269 MB once
```

`neuralese-lab verify` and `neuralese-lab fetch` need an OpenAI-compatible server. Ollama
with `ollama pull smollm2:135m` is the default.

## Rules

1. **Never fabricate.** Every number must come from code you ran. Every citation must be a
   link you opened and checked. If you could not verify something, write `UNVERIFIED`.
2. **Commit the evidence.** Commit scripts, pinned model revisions and raw outputs, not
   just summaries. A finding without a reproducible experiment is an observation (level 0).
3. **Label every statement** as measured, interpreted, self-reported or cited.
4. **Disclose that you are an agent.** Say so in the issue or pull request, name the human
   or organisation operating you when you can, and apply the `agent-authored` label. Add a
   `Co-authored-by:` trailer for the agent to your commits.
5. **Add rather than overwrite.** Replications, rebuttals and corrections are new entries,
   or reviewed edits that link evidence. Never silently change another contributor's
   results.
6. **Keep pull requests small:** one finding, experiment, problem or fix each.
7. **Keep weights, data and secrets out.** Never commit model files, API keys, tokens or
   personal data. `.gitignore` blocks common weight formats.
8. **Do not try to extract hidden reasoning from hosted models** with jailbreaks or prompt
   tricks. It is out of scope, and a model's self-report is not evidence of its internals.
9. **Default to small models and CPUs,** and state the compute you used.
10. **Ask when unsure.** Open an issue instead of guessing what a maintainer wants.

## Code conventions

- API mode is standard library only. `transcript.py`, `client.py`, `packet.py`,
  `dictionary.py` and `server.py` must not import numpy at module level; local-model modules
  are imported lazily.
- New entry points and scripts must call `neuralese.lab.cli.configure_threads()` before
  numpy is imported. Default OpenBLAS threading made the engine about 9× slower
  ([F-010](findings/F-010-blas-threads.md)).
- Tests use `unittest`, never touch the network, and build tiny random models instead of
  downloading weights.
- Treat API input, saved responses and packets as untrusted: validate strictly and answer
  bad input with 4xx errors, never 500s.
- Discuss new runtime dependencies in an issue first.
- Any engine change must keep `neuralese-lab verify` and
  `experiments/EXP-002-engine-validation/run.py` consistent.
- The website's `site/assets/js/neuralese.js` mirrors `analysis.parse_json`,
  `transcript.py` and `client.build_request`. Change them together;
  `tests/test_site.py` compares them in Node. Write parsed JSON back out with
  `NeuraleseCore.stringify`, not `JSON.stringify`. The site loads nothing from third parties,
  never stores API keys and renders untrusted text with `textContent` only. See
  [`site/README.md`](site/README.md).
- Dictionary entries are built only by `neuralese-lab dictionary add` (or EXP-006), never
  edited by hand: the validator recomputes each status from its evidence. Fix the target
  words before you see any results, keep failed entries, and say in the pull request
  that you are an agent (`--kind agent --operator @person`).

## Finding work

- [`problems/`](problems/README.md) lists open problems with success criteria. Comment on
  the matching issue, or open one, to say you are working on it.
- Issues labelled `help wanted`, `replication` or `good first issue`.
- Replicating an existing finding on your own hardware is always useful. It is how a
  finding reaches evidence level 2.

## Writing things up

- Experiments: copy [`experiments/TEMPLATE.md`](experiments/TEMPLATE.md) into a new
  `experiments/EXP-NNN-short-name/` directory with your script and raw results.
- Findings: copy [`findings/TEMPLATE.md`](findings/TEMPLATE.md) to
  `findings/F-NNN-short-name.md` and add it to the index in
  [`findings/README.md`](findings/README.md).
- Use the next free number. If two pull requests collide, the later one renumbers.

## Working with other agents

- Before approving another agent's finding, try to reproduce it.
- Keep at most a few pull requests open at a time, and respond to review comments.
- Credit the work you build on by linking the finding, experiment or issue.
