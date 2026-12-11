# P-012: Monitoring latent channels between agents

| | |
|---|---|
| **Status** | Open |
| **Difficulty** | Medium (engineering) |
| **Compute** | CPU |
| **Builds on** | [P-005](P-005-latent-agent-messages.md), [neuralese packets](../docs/toolkit.md#communicating-in-neuralese) |

## Why it matters

When agents exchange vectors, logs of their *words* no longer describe what passed between
them. Operators and auditors need a "Wireshark for agents": capture every latent message
with provenance, keep the original bytes, and show readable transcriptions next to them,
labelled as interpretations.

## What we know

- *Measured.* `neuralese-packet/1` already carries vectors with model, layer and weights
  fingerprint. It is a natural wire and log format.
- *Interpreted.* Transcriptions are lossy (findings F-003, F-005 and F-007), so a monitor
  must keep the raw packet as evidence and never replace it with a translation.

## Suggested approach

1. Add an append-only capture API, `POST /api/lab/capture`, that stores raw packets and
   messages with sender, receiver, trace ID, timestamps and a SHA-256 of the exact bytes.
2. Add a timeline view that shows each captured packet with its readouts, clearly labelled
   as interpretations, and links to the raw evidence.
3. Integrate with the agents from [P-005](P-005-latent-agent-messages.md).

## Success criteria

- Captured evidence is byte-identical on export and verifiable by hash.
- Transcriptions are never stored in place of evidence.
- Tests cover authorization, size limits and malformed packets.
- A demo where an observer follows a latent conversation between two agents.

## Getting started

- Follow the security posture of `neuralese/lab/server.py`: loopback by default, a bearer
  token, Host and Origin checks, strict JSON and no request logging.
- Discuss the storage design in an issue before building it.
