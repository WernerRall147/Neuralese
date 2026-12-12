"""Layer transcripts and layer profiles: reading the residual stream with the logit lens.

The logit lens applies the model's own final norm and unembedding to an intermediate
residual state and asks: "if the model stopped here, what would it predict next?"
It needs no training and runs in milliseconds, but it is a biased probe; early
layers often decode poorly through the final unembedding (Belrose et al., 2023).
"""

import math

import numpy as np

from .engine import log_softmax

LN2 = math.log(2)
LIMITATIONS = [
    "Logit-lens readouts are model-specific measurements, not literal thoughts.",
    "Early layers can be misread through the final unembedding (representational drift).",
    "Position 0 often acts as an attention sink with atypical, very large activations.",
]


def capture(engine, text, limit=128, ids=None):
    """Return token ids and every residual state ``[layers + 1, tokens, d_model]``."""
    ids = engine.encode(text, limit) if ids is None else list(ids)
    return ids, engine.forward(ids, collect=True, logits=None).states


def token_entry(engine, token_id, value=None, key="p"):
    entry = {"id": int(token_id), "token": engine.token_text(int(token_id))}
    if value is not None:
        entry[key] = float(value)
    return entry


def top_tokens(scores, k):
    best = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(scores, best, -1), axis=-1)
    return np.take_along_axis(best, order, -1)


def _lens(engine, states):
    return log_softmax(engine.unembed(states))


def layer_transcript(engine, text, top_k=3, limit=128, ids=None):
    """Logit-lens top-k prediction for every layer and position."""
    ids, states = capture(engine, text, limit, ids)
    count, depth = len(ids), len(states)
    final = _lens(engine, states[-1])
    p_final = np.exp(final)
    top1 = np.empty((depth, count), dtype=np.int64)
    layers = []
    for index, state in enumerate(states):
        logprobs = final if index == depth - 1 else _lens(engine, state)
        probs = np.exp(logprobs)
        best = top_tokens(logprobs, top_k)
        top1[index] = best[:, 0]
        entropy = -(probs * logprobs).sum(-1) / LN2
        kl = (p_final * (final - logprobs)).sum(-1) / LN2
        layers.append({"layer": index, "positions": [{
            "top": [token_entry(engine, t, probs[pos, t]) for t in best[pos]],
            "entropy_bits": float(entropy[pos]),
            "kl_to_final_bits": max(0.0, float(kl[pos])),
        } for pos in range(count)]})
    convergence = []
    for pos in range(count):
        layer = depth - 1
        while layer > 0 and top1[layer - 1, pos] == top1[-1, pos]:
            layer -= 1
        convergence.append(layer)
    return {
        "evidence": "layer_transcript",
        "method": "logit_lens",
        "model": engine.info(),
        "tokens": [token_entry(engine, t) for t in ids],
        "layers": layers,
        "convergence_layer": convergence,
        "limitations": LIMITATIONS,
    }


def layer_profile(engine, text, limit=128):
    """Per-layer measurements of what the residual stream encodes for this text."""
    ids, states = capture(engine, text, limit)
    ids = np.asarray(ids)
    count = len(ids)
    final = _lens(engine, states[-1])
    p_final, final_top = np.exp(final), final.argmax(-1)
    unit = engine.unit_embeddings()
    rows = []
    for index, state in enumerate(states):
        logprobs = _lens(engine, state)
        top1 = logprobs.argmax(-1)
        norms = np.linalg.norm(state, axis=-1)
        directions = state / np.maximum(norms[:, None], 1e-12)
        cosine = directions @ unit.T
        current_rank = 1 + (cosine > cosine[np.arange(count), ids][:, None]).sum(-1)
        next_rank = 1 + (logprobs[:-1] > logprobs[np.arange(count - 1), ids[1:]][:, None]).sum(-1)
        rest = directions[1:]
        anisotropy = None
        if len(rest) >= 2:
            similarity = rest @ rest.T
            anisotropy = float((similarity.sum() - np.trace(similarity)) / (len(rest) * (len(rest) - 1)))
        rows.append({
            "layer": index,
            "current_token_nearest": float(np.mean(current_rank == 1)),
            "current_token_median_rank": float(np.median(current_rank)),
            "next_token_top1": float(np.mean(next_rank == 1)) if count > 1 else None,
            "next_token_median_rank": float(np.median(next_rank)) if count > 1 else None,
            "agrees_with_final": float(np.mean(top1 == final_top)),
            "entropy_bits": float((-(np.exp(logprobs) * logprobs).sum(-1) / LN2).mean()),
            "kl_to_final_bits": max(0.0, float(((p_final * (final - logprobs)).sum(-1) / LN2).mean())),
            "norm_position_0": float(norms[0]),
            "norm_other_positions": float(norms[1:].mean()) if count > 1 else None,
            "anisotropy": anisotropy,
        })
    identity_until = -1
    while identity_until + 1 < len(rows) and rows[identity_until + 1]["current_token_nearest"] >= 0.5:
        identity_until += 1
    prediction_from = next(
        (row["layer"] for row in rows if row["agrees_with_final"] >= 0.5), None
    )
    return {
        "evidence": "layer_profile",
        "method": "logit_lens + nearest input embedding (cosine)",
        "model": engine.info(),
        "tokens": [token_entry(engine, t) for t in ids],
        "layers": rows,
        "summary": {
            "identity_until_layer": identity_until if identity_until >= 0 else None,
            "prediction_from_layer": prediction_from,
            "final_next_token_accuracy": rows[-1]["next_token_top1"],
        },
        "limitations": LIMITATIONS + [
            "Short texts give noisy averages; anisotropy excludes position 0.",
        ],
    }


def _cell(text, width):
    shown = text.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    if not shown.strip():
        shown = f'"{shown}"'
    return (shown[: width - 1] + "~") if len(shown) > width else shown


def render_transcript(result, positions=8, stride=1, width=11):
    tokens = result["tokens"]
    start = max(0, len(tokens) - positions)
    model = result["model"]
    lines = [
        f"Layer transcript (logit lens): {model['model']}, {model['layers']} layers",
        "Each cell: top-1 next-token prediction if the model stopped at that layer (probability).",
        "",
        "layer | " + " | ".join(_cell(t["token"], width).ljust(width + 5) for t in tokens[start:]),
    ]
    last = len(result["layers"]) - 1
    for row in reversed(result["layers"]):
        if row["layer"] not in (0, last) and row["layer"] % stride:
            continue
        cells = [
            f"{_cell(entry['top'][0]['token'], width).ljust(width)} {entry['top'][0]['p']:.2f}"
            for entry in row["positions"][start:]
        ]
        lines.append(f"{row['layer']:5d} | " + " | ".join(cells))
    lines += [
        "",
        "converges at layer: " + " ".join(
            str(layer) for layer in result["convergence_layer"][start:]
        ),
    ]
    if start:
        lines.append(f"(showing the last {positions} of {len(tokens)} positions)")
    return "\n".join(lines)


def render_profile(result):
    model = result["model"]
    lines = [
        f"Layer profile: {model['model']} ({len(result['tokens'])} tokens)",
        "cur = median rank of the current token among input embeddings (cosine; 1 = nearest)",
        "next = median rank of the actual next token under the logit lens (1 = top prediction)",
        "final = share of positions whose lens top-1 matches the final layer; H, KL in bits",
        "",
        "layer      cur     next  final      H     KL   |h|pos0  |h|rest  aniso",
    ]
    for row in result["layers"]:
        final = "    -" if row["agrees_with_final"] is None else f"{row['agrees_with_final']:5.0%}"
        next_rank = row["next_token_median_rank"]
        lines.append(
            f"{row['layer']:5d}  {row['current_token_median_rank']:7.0f}  "
            f"{'      -' if next_rank is None else format(next_rank, '7.0f')}  {final}"
            f"  {row['entropy_bits']:5.2f}  {row['kl_to_final_bits']:5.2f}"
            f"  {row['norm_position_0']:7.1f}  {(row['norm_other_positions'] or 0):7.1f}"
            f"  {'' if row['anisotropy'] is None else format(row['anisotropy'], '5.2f')}"
        )
    summary = result["summary"]
    lines += [
        "",
        f"The current token stays the nearest embedding through layer {summary['identity_until_layer']}; "
        f"the final prediction is readable from layer {summary['prediction_from_layer']}.",
    ]
    return "\n".join(lines)
