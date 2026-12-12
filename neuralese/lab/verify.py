"""Cross-check the numpy engine against an independent runtime serving the same weights.

Ollama (llama.cpp) is asked for the next-token top-k logprobs of raw prompts, and
the numpy engine's full distribution is compared on the same tokens. Agreement is
evidence that the engine computes the published model; it is not a proof.
"""

import numpy as np

from . import client, transcript
from .engine import log_softmax

DEFAULT_PROMPTS = (
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, there was a little",
    "1, 2, 3, 4,",
)


def _token_index(engine):
    index, seen = {}, set()
    for token_id in range(engine.output_size):
        text = engine.token_text(token_id)
        if text in seen:
            index.pop(text, None)
        else:
            index[text] = token_id
            seen.add(text)
    return index


def against_ollama(engine, ollama_model, base_url=client.DEFAULT_BASE_URLS["ollama-generate"],
                   prompts=DEFAULT_PROMPTS, top=8):
    index = _token_index(engine)
    rows = []
    for prompt in prompts:
        ids = engine.encode(prompt)
        mine = log_softmax(engine.forward(ids).logits.astype(np.float64))
        path, body = client.build_request("ollama-generate", ollama_model, prompt,
                                          top_logprobs=top, max_tokens=1)
        reference = transcript.normalize(
            client.fetch(base_url, "ollama-generate", path, body)
        )["steps"][0]["top"]
        compared = [(alt, index[alt["token"]]) for alt in reference if alt["token"] in index]
        diffs = [abs(float(mine[token_id]) - alt["logprob"]) for alt, token_id in compared]
        mine_top = [int(t) for t in np.argsort(-mine)[:len(reference)]]
        rows.append({
            "prompt": prompt,
            "tokens": len(ids),
            "compared": len(compared),
            "max_abs_logprob_diff": max(diffs) if diffs else None,
            "same_top1": bool(compared) and compared[0][1] == mine_top[0],
            "same_order": [token_id for _, token_id in compared] == mine_top[:len(compared)],
        })
    worst = max((r["max_abs_logprob_diff"] or 0) for r in rows)
    return {
        "evidence": "engine_verification",
        "model": engine.info(),
        "reference": {"runtime": "ollama", "model": ollama_model, "base_url": base_url},
        "prompts": rows,
        "consistent": all(r["same_top1"] for r in rows) and worst < 0.25,
        "limitations": [
            "Quantized or F16 references differ slightly from float32; compare rankings first.",
            "A few prompts cannot prove equivalence on all inputs.",
        ],
    }


def render(result):
    lines = [
        f"Engine verification: {result['model']['model']} vs {result['reference']['model']} "
        f"({result['reference']['runtime']})",
        "",
        "tokens  compared  max|dlogprob|  top-1  order  prompt",
    ]
    for row in result["prompts"]:
        diff = row["max_abs_logprob_diff"]
        lines.append(
            f"{row['tokens']:6d}  {row['compared']:8d}  {'-' if diff is None else format(diff, '13.4f')}"
            f"  {'same' if row['same_top1'] else 'DIFF':>5}  {'same' if row['same_order'] else 'diff':>5}"
            f"  {row['prompt']!r}"
        )
    lines += ["", "consistent" if result["consistent"] else "NOT consistent: investigate before trusting readouts"]
    return "\n".join(lines)
