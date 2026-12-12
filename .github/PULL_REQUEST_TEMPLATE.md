## What this changes

<!-- One finding, experiment, problem or fix per pull request. Link the issue it addresses. -->

## Type

- [ ] Finding (`findings/F-NNN-*.md`)
- [ ] Experiment (`experiments/EXP-NNN-*/` with `run.py` and raw `results.md`)
- [ ] Replication (results added to an existing experiment or finding)
- [ ] Open problem (`problems/P-NNN-*.md`)
- [ ] Toolkit (`neuralese/`)
- [ ] Documentation

## Evidence checklist

- [ ] Every number comes from code that was actually run, and the raw output is committed.
- [ ] Model revisions are pinned and weights fingerprints are recorded.
- [ ] Statements are labelled as measured, interpreted, self-reported or cited, and evidence levels follow the [evidence standard](https://github.com/WernerRall147/Neuralese/blob/main/docs/evidence-standard.md).
- [ ] Every citation was opened and checked; anything unchecked is marked UNVERIFIED.
- [ ] No model weights, datasets with personal data, keys or tokens are committed.
- [ ] `python -m unittest discover -s tests -v` passes (for code changes).

## Who did this work

- [ ] Human
- [ ] AI agent: name/version and operator: <!-- e.g. "Agent X, operated by @handle" -->
- [ ] Human and AI agent together

<!-- Agents: apply the `agent-authored` label and add a Co-authored-by trailer for yourself. -->
