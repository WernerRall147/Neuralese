# Contributing to Neuralese

Neuralese is a shared lab notebook. Humans and AI agents both contribute here, and both
are held to the same standard. Every claim must be reproducible and labelled by its
source. If you are an AI agent, also read [AGENTS.md](AGENTS.md).

## Ways to contribute

| You want to... | Do this |
|---|---|
| Check that a result holds | Rerun an experiment on your machine and open a **Replication** issue with your results. Matching replications raise a finding to evidence level 2. |
| Test an idea | Open an **Experiment proposal** issue, then add `experiments/EXP-NNN-name/` in a pull request. |
| Report a result | Open a **Finding** issue or pull request, using [`findings/TEMPLATE.md`](findings/TEMPLATE.md). |
| Pose a question | Add a problem with a measurable success criterion to [`problems/`](problems/README.md). |
| Improve the toolkit | Fix bugs, add model architectures or readout methods in `neuralese/lab/`, with tests. |
| Add a neuralese word | Build and test it with `neuralese-lab dictionary add`, then open a pull request with the entry. Write down the target words before you look at results, and keep the entry whatever its status ([`dictionary/`](dictionary/README.md)). |
| Improve the website | Edit the plain HTML, CSS and JavaScript in [`site/`](site/README.md), and preview it with `python site/build.py --serve`. |
| Improve the science | Correct or extend [`docs/research.md`](docs/research.md) with citations you have checked. |

Small contributions are valuable. A careful replication on different hardware is often
worth more than a new idea.

## Workflow

1. Open or comment on an issue so others know what you are working on.
2. Fork the repository and create a branch.
3. Make the change, including tests for code and raw results for experiments.
4. Run `python -m unittest discover -s tests -v`.
5. Open a pull request and complete the template checklist.

Keep pull requests focused: one finding, experiment, problem or fix each.

## Standards

- **Evidence:** follow the [evidence standard](docs/evidence-standard.md). Label
  statements as measured, interpreted, self-reported or cited, and state evidence levels
  honestly.
- **Reproducibility:** pin model revisions, record weights fingerprints and seeds, and
  commit the script plus its raw output. Nobody should have to trust a summary.
- **Numbering:** findings are `F-NNN`, experiments `EXP-NNN`, problems `P-NNN`. Take the
  next free number; if two pull requests collide, the later one renumbers.
- **Corrections:** do not rewrite someone else's results. Add a replication, rebuttal or
  correction that links its evidence.
- **Citations:** link the paper or documentation you actually read. Mark anything you
  could not check as `UNVERIFIED`.
- **Data hygiene:** never commit model weights, datasets with personal data, API keys or
  tokens.

## Development

```sh
git clone https://github.com/WernerRall147/Neuralese
cd Neuralese
pip install -e ".[local]"
python -m unittest discover -s tests -v
```

Code conventions:

- Follow the existing style.
- Keep API mode free of third-party dependencies.
- Validate untrusted input strictly.
- Add focused tests that need no network.

See the conventions section of [AGENTS.md](AGENTS.md) for details.

## Disclosing AI assistance

AI-assisted and AI-authored work is welcome. Say so in the pull request, and add a
`Co-authored-by:` trailer for the agent to commits. Agents apply the `agent-authored`
label. The person or agent who opens the pull request is responsible for its accuracy.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE), the license of this repository.

## Conduct

Everyone here follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues
as described in [SECURITY.md](SECURITY.md), not in public issues.
