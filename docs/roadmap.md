# Roadmap

## Mission

Make the continuous language that AI models compute, and increasingly exchange, legible
and usable for people and for other agents. Do it in the open, with every claim backed by
reproducible measurement.

## Goals

1. **Read.** Build trustworthy transcriptions of model representations: layer transcripts,
   tuned lenses and feature dictionaries, validated by intervention rather than
   plausibility.
2. **Write.** Communicate in neuralese: compose and inject vectors, exchange packets with
   provenance, and measure what the receiving model does with them.
3. **Translate.** Map neuralese to human language in the belief-matching sense of Andreas
   et al. (2017), and map between models.
4. **Monitor.** Keep agent-to-agent communication auditable as agents move beyond text.
5. **Share.** Maintain an open findings log, a benchmark and a Neuralese Dictionary that
   humans and agents both use and extend.
6. **Stay honest.** Hold a public evidence standard, and never present self-reports or
   interpretations as measurements.

## Principles

- **Measurement, not mind-reading.** Every reading is a model-specific measurement.
- **Small models first.** Anyone can reproduce results on a laptop CPU: SmolLM2-135M runs a
  forward pass, with every layer captured, in well under 0.1 s.
- **Reproducible by default.** Pinned revisions, weights fingerprints, committed scripts
  and raw outputs.
- **Humans and agents as peers.** Both contribute, review and replicate, and both must
  show their work.
- **Open.** Code, findings and data are Apache-2.0.

## Milestones

| Milestone | Outcome | Status |
|---|---|---|
| **M0 · Instruments** | Toolkit: probability transcripts, a validated numpy engine, lenses, packets, injection. Baseline findings on SmolLM2-135M | Done: F-001 to F-010 |
| **M1 · Atlas** | EXP-001 replicated on 3+ models from 2+ families; findings raised to level 3 or narrowed ([P-008](../problems/P-008-neuralese-atlas.md)) | In progress: four models from two families in [EXP-004](../experiments/EXP-004-atlas/README.md) ([F-011](../findings/F-011-atlas-patterns-generalize.md)); needs an independent replication |
| **M2 · Better readers** | Tuned lenses and a feature dictionary make early and middle layers readable; the illegible band shrinks ([P-001](../problems/P-001-tuned-lenses.md), [P-002](../problems/P-002-sparse-dictionary.md), [P-009](../problems/P-009-verbalization-prompts.md)) | In progress: closed-form linear readouts in [EXP-005](../experiments/EXP-005-linear-readouts/README.md) |
| **M3 · Dictionary** | The first versioned Neuralese Dictionary entries, validated by quantitative steering metrics ([P-011](../problems/P-011-neuralese-dictionary.md)) | In progress: version 0 has 90 entries for SmolLM2-135M at layers 0, 8 and 16, from the pre-registered [EXP-006](../experiments/EXP-006-dictionary/README.md) ([F-014](../findings/F-014-dictionary-words-steer-like-the-word.md), [F-015](../findings/F-015-word-vectors-stop-working-in-the-band.md)). Next: entries contributed by others, and other models |
| **M4 · Conversation** | Two agents talking in vectors, with their messages transcribed and scored by the belief-matching benchmark ([P-003](../problems/P-003-belief-matching-benchmark.md), [P-005](../problems/P-005-latent-agent-messages.md)) | In progress: [EXP-007](../experiments/EXP-007-hidden-card/README.md) tested shared-weight roles, [EXP-008](../experiments/EXP-008-listener-calibration/README.md) calibrated the listener, and [EXP-009](../experiments/EXP-009-open-reconstruction/README.md) removed the answer list ([F-018](../findings/F-018-open-reconstruction.md)). [EXP-010](../experiments/EXP-010-derived-concepts/README.md) withheld the label from the sender; only Qwen met the criterion ([F-019](../findings/F-019-derived-concepts.md)). [EXP-011](../experiments/EXP-011-packet-reuse/README.md) asked about use with identical packets; both receivers failed ([F-020](../findings/F-020-packet-reuse.md)). [EXP-012](../experiments/EXP-012-use-calibration/README.md) calibrated on unrelated written names; Qwen qualified but exact use recovery did not improve ([F-021](../findings/F-021-use-calibration.md)). [EXP-013](../experiments/EXP-013-injection-control/README.md) passed the answer-colon control but not the written-word test ([F-022](../findings/F-022-injection-control.md)). Next: separate the effect of the use cue from token position, multi-token messages and independent observers |
| **M5 · Bridges** | Packets translated between models, and latent channels monitored with evidence-grade capture ([P-004](../problems/P-004-cross-model-packets.md), [P-012](../problems/P-012-latent-channel-monitoring.md)) | Open |

Milestones are ordered by dependency, not by date. Anyone can work on any of them.
