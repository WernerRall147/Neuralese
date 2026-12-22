# Experiments

An experiment is a question, a protocol, a script, and the raw output that script produced.
Findings cite experiments; experiments never depend on findings.

| ID | Question | Status |
|---|---|---|
| [EXP-001](EXP-001-smollm2-baseline/README.md) | What can training-free methods read from, and write into, SmolLM2-135M's residual stream? | Complete |
| [EXP-002](EXP-002-engine-validation/README.md) | Does the numpy engine compute the published models exactly, and how much do runtimes differ? | Complete |
| [EXP-003](EXP-003-cpu-threading/README.md) | How does BLAS threading affect laptop-CPU research speed? | Complete |
| [EXP-004](EXP-004-atlas/README.md) | Which SmolLM2-135M findings hold in other sizes and families, at the same relative depth? | Complete |
| [EXP-005](EXP-005-linear-readouts/README.md) | Is the illegible band empty, or only unreadable by training-free tools? | Complete |
| [EXP-006](EXP-006-dictionary/README.md) | Can single words be written as vectors the model treats as the word, and how deep does that work? Builds the Neuralese Dictionary | Complete, pre-registered |
| [EXP-007](EXP-007-hidden-card/README.md) | Can the listener pick a hidden card, and does an English substitution preserve its response to a packet? | Complete, fixed protocol |
| [EXP-008](EXP-008-listener-calibration/README.md) | Does calibrating the English listener change the result across prompts, card orders and model families? | Complete, fixed protocol plus exploratory checks |
| [EXP-009](EXP-009-open-reconstruction/README.md) | Can a listener reconstruct a held-out word from a vector without seeing candidate answers? Do errors follow the last example? | Complete, precommitted protocol |
| [EXP-010](EXP-010-derived-concepts/README.md) | Can a single pre-answer state carry a label inferred from a description that omits the label? | Complete, joint prediction failed |
| [EXP-011](EXP-011-packet-reuse/README.md) | Can an identical archived packet answer a question about the object's use rather than its name? | Complete, both checkpoints failed |
| [EXP-012](EXP-012-use-calibration/README.md) | Does a receiver validated on unrelated written names recover uses from the unchanged packets? | Complete, only Qwen qualified and its transfer prediction failed |
| [EXP-013](EXP-013-injection-control/README.md) | Can the same layer-16 intervention elicit a use from the written word or the subsequent answer cue? | Complete, primary failed and positive control passed |

## Running an experiment

```sh
pip install -e ".[local]"
python experiments/EXP-001-smollm2-baseline/run.py > my-results.md
```

The same protocol runs on other `llama`, `qwen2` and `qwen3` checkpoints with
`--model <repo> --revision <commit>`; EXP-004 does this for four models.

Compare your output with the committed `results.md`, then report it as a replication: add
a row to the experiment's **Replications** table, or open a **Replication** issue.

## Adding an experiment

1. Create `experiments/EXP-NNN-short-name/` with the next free number.
2. Add a `README.md` based on [`TEMPLATE.md`](TEMPLATE.md), and a `run.py` that pins the
   model revision and prints provenance.
3. Commit the raw output as `results.md`, exactly as the script produced it.
4. Open a pull request. Findings that use the experiment can follow in the same pull
   request or a later one.

Scripts must:

- run on a laptop CPU, or say clearly what they need;
- call `neuralese.lab.cli.configure_threads()` before numpy is imported;
- record the model commit, weights fingerprint, and software and hardware versions;
- never commit downloaded weights or data that cannot be redistributed.
