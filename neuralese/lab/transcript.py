"""Readable transcripts of per-token probability evidence ("logprobs").

OpenAI-compatible and Ollama servers can return, for every generated token, the
log-probability of the chosen token and of its strongest alternatives. That is the
only slice of a model's continuous computation such APIs expose: measured evidence
about which continuations competed at each step. It is not a hidden-state readout,
private reasoning, or a translation of either.
"""

import json
import math

from ..analysis import InvalidMessage

LN2 = math.log(2)
MAX_STEPS = 100_000
MAX_ALTERNATIVES = 100
FETCH_FORMAT = "neuralese-fetch/1"
# OpenAI reports -9999.0 when a sampled token falls outside the top 20.
SENTINEL_LOGPROB = -9999.0


def _text(value, where):
    if not isinstance(value, str):
        raise InvalidMessage(f"{where} must be a string")
    return value


def _logprob(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidMessage(f"{where} must be a finite number")
    try:
        value = float(value)
    except OverflowError:
        raise InvalidMessage(f"{where} is out of range") from None
    if not math.isfinite(value):
        raise InvalidMessage(f"{where} must be a finite number")
    if value > 1e-3:
        raise InvalidMessage(f"{where} must be a log-probability (<= 0)")
    # Anything below the sentinel is equally "effectively impossible or unreported".
    return max(min(value, 0.0), SENTINEL_LOGPROB)


def _byte_values(value, where):
    if value is None:
        return None
    if not isinstance(value, list) or any(
        isinstance(b, bool) or not isinstance(b, int) or not 0 <= b <= 255 for b in value
    ):
        raise InvalidMessage(f"{where} must be a list of byte values")
    return value


def _alternatives(items, where):
    if items is None:
        return []
    if not isinstance(items, list) or len(items) > MAX_ALTERNATIVES:
        raise InvalidMessage(f"{where} must be a list of at most {MAX_ALTERNATIVES} entries")
    top = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise InvalidMessage(f"{where}[{index}] must be an object")
        top.append({
            "token": _text(item.get("token"), f"{where}[{index}].token"),
            "logprob": _logprob(item.get("logprob"), f"{where}[{index}].logprob"),
        })
    return sorted(top, key=lambda alt: alt["logprob"], reverse=True)


def _entries(entries, where):
    if not isinstance(entries, list) or len(entries) > MAX_STEPS:
        raise InvalidMessage(f"{where} must be a list of at most {MAX_STEPS} entries")
    steps = []
    for index, entry in enumerate(entries):
        place = f"{where}[{index}]"
        if not isinstance(entry, dict):
            raise InvalidMessage(f"{place} must be an object")
        steps.append({
            "token": _text(entry.get("token"), f"{place}.token"),
            "logprob": _logprob(entry.get("logprob"), f"{place}.logprob"),
            "bytes": _byte_values(entry.get("bytes"), f"{place}.bytes"),
            "top": _alternatives(entry.get("top_logprobs"), f"{place}.top_logprobs"),
        })
    return steps


def _legacy(logprobs):
    tokens = logprobs.get("tokens")
    values = logprobs.get("token_logprobs")
    tops = logprobs.get("top_logprobs")
    if tops is None and isinstance(tokens, list):
        tops = [None] * len(tokens)
    if not all(isinstance(x, list) for x in (tokens, values, tops)) or not (
        len(tokens) == len(values) == len(tops) <= MAX_STEPS
    ):
        raise InvalidMessage("Legacy logprobs need equal-length tokens and token_logprobs")
    steps = []
    for index, (token, value, top) in enumerate(zip(tokens, values, tops)):
        if value is None:
            continue  # Echoed prompt tokens have no prediction.
        if top is not None and not isinstance(top, dict):
            raise InvalidMessage(f"top_logprobs[{index}] must be an object")
        steps.append({
            "token": _text(token, f"tokens[{index}]"),
            "logprob": _logprob(value, f"token_logprobs[{index}]"),
            "bytes": None,
            "top": _alternatives(
                [{"token": t, "logprob": lp} for t, lp in (top or {}).items()],
                f"top_logprobs[{index}]",
            ),
        })
    return steps


def normalize(document):
    """Normalize a saved fetch, OpenAI (chat or legacy) or Ollama response."""
    request = None
    if isinstance(document, dict) and document.get("format") == FETCH_FORMAT:
        request = document.get("request")
        document = document.get("response")
    if not isinstance(document, dict):
        raise InvalidMessage("Expected a JSON object response")
    model = document.get("model") if isinstance(document.get("model"), str) else None
    if "choices" in document:
        choices = document["choices"]
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise InvalidMessage("choices must be a nonempty list of objects")
        logprobs = choices[0].get("logprobs")
        if isinstance(logprobs, dict) and "content" in logprobs:
            source, steps = "openai-chat", _entries(logprobs["content"], "logprobs.content")
        elif isinstance(logprobs, dict) and "tokens" in logprobs:
            source, steps = "openai-completions", _legacy(logprobs)
        else:
            raise InvalidMessage(
                "Response has no logprobs; request them with logprobs=true and top_logprobs=k"
            )
    elif "logprobs" in document:
        source, steps = "ollama", _entries(document["logprobs"], "logprobs")
    else:
        raise InvalidMessage(
            "Unrecognized response: expected OpenAI choices[].logprobs or Ollama logprobs"
        )
    if not steps:
        raise InvalidMessage("Response contains no generated-token logprobs")
    if all(step["bytes"] is not None for step in steps):
        text = b"".join(bytes(step["bytes"]) for step in steps).decode("utf-8", "replace")
    else:
        text = "".join(step["token"] for step in steps)
    return {"source_format": source, "model": model, "request": request, "text": text,
            "steps": steps}


def analyze(transcript, branch_threshold=0.5):
    """Add per-step uncertainty measurements and a summary to a normalized transcript.

    Only the top-k alternatives are visible, so entropy is reported as a lower bound:
    unseen probability mass is treated as a single outcome.
    """
    steps = []
    for step in transcript["steps"]:
        probabilities = [math.exp(alt["logprob"]) for alt in step["top"]]
        total = sum(probabilities)
        if total > 1:
            probabilities = [p / total for p in probabilities]
            total = 1.0
        tail = 1.0 - total
        entropy = -sum(p * math.log(p) for p in probabilities if p > 0)
        if tail > 1e-12:
            entropy -= tail * math.log(tail)
        rank = next(
            (r for r, alt in enumerate(step["top"], 1) if alt["token"] == step["token"]), None
        )
        unknown = step["logprob"] <= SENTINEL_LOGPROB
        top_p = probabilities[0] if probabilities else math.exp(step["logprob"])
        steps.append({
            "token": step["token"],
            "p": math.exp(step["logprob"]),
            "surprisal_bits": None if unknown else -step["logprob"] / LN2,
            "outside_reported_top": unknown,
            "entropy_bits_lower_bound": entropy / LN2,
            "visible_mass": total,
            "rank": rank,
            "margin_bits": (
                (step["top"][0]["logprob"] - step["top"][1]["logprob"]) / LN2
                if len(step["top"]) > 1 else None
            ),
            "branch": top_p < branch_threshold or rank not in (None, 1) or unknown,
            "alternatives": [
                {"token": alt["token"], "p": p}
                for alt, p in zip(step["top"], probabilities) if alt["token"] != step["token"]
            ],
        })
    count = len(steps)
    known = [s["surprisal_bits"] for s in steps if s["surprisal_bits"] is not None]
    mean_surprisal = sum(known) / len(known) if known else None
    try:
        perplexity = 2 ** mean_surprisal if known else None
    except OverflowError:
        perplexity = None
    summary = {
        "tokens": count,
        "perplexity": perplexity,
        "mean_surprisal_bits": mean_surprisal,
        "tokens_outside_reported_top": count - len(known),
        "mean_entropy_bits_lower_bound": sum(s["entropy_bits_lower_bound"] for s in steps) / count,
        "mean_visible_mass": sum(s["visible_mass"] for s in steps) / count,
        "branch_points": [i for i, s in enumerate(steps) if s["branch"]],
        "least_confident": sorted(range(count), key=lambda i: steps[i]["p"])[:5],
    }
    return {
        "evidence": "probability_transcript",
        "source_format": transcript["source_format"],
        "model": transcript["model"],
        "request": transcript["request"],
        "text": transcript["text"],
        "steps": steps,
        "summary": summary,
        "limitations": [
            "Logprobs describe the output distribution only; hidden states are not exposed.",
            "Entropy is a lower bound computed from the visible top-k alternatives.",
            "A transcript shows competing continuations, not reasons or intent.",
        ],
    }


def show(token, width=None):
    shown = json.dumps(token, ensure_ascii=False)
    if width and len(shown) > width:
        shown = shown[: width - 2] + "~\""
    return shown


def superposition(steps, limit=3):
    parts = []
    for step in steps:
        if step["branch"] and step["alternatives"]:
            options = [step["token"]] + [alt["token"] for alt in step["alternatives"][:limit]]
            parts.append("{" + "|".join(show(option)[1:-1] for option in options) + "}")
        else:
            parts.append(step["token"])
    return "".join(parts)


def render(result, alternatives=3):
    summary = result["summary"]
    perplexity = "n/a" if summary["perplexity"] is None else f"{summary['perplexity']:.2f}"
    lines = [
        f"Probability transcript: {result['model'] or 'unknown model'} "
        f"({result['source_format']}, {summary['tokens']} tokens)",
        f"perplexity {perplexity} | mean entropy >= "
        f"{summary['mean_entropy_bits_lower_bound']:.2f} bits | visible mass "
        f"{summary['mean_visible_mass']:.0%} | branch points {len(summary['branch_points'])}",
    ]
    if summary["tokens_outside_reported_top"]:
        lines.append(f"{summary['tokens_outside_reported_top']} chosen tokens were outside the "
                     "reported top alternatives (sentinel logprob; excluded from perplexity)")
    lines += ["", "    #  token                  p  H>=bits  alternatives"]
    for index, step in enumerate(result["steps"]):
        others = "  ".join(
            f"{show(alt['token'], 14)} {alt['p']:.2f}"
            for alt in step["alternatives"][:alternatives]
        )
        lines.append(
            f"{'*' if step['branch'] else ' '}{index:4d}  {show(step['token'], 18):<18} "
            f"{step['p']:5.2f}  {step['entropy_bits_lower_bound']:7.2f}  {others}"
        )
    lines += [
        "",
        "* branch point. Superposition text ({chosen|alternatives} where the model was torn):",
        superposition(result["steps"]),
    ]
    return "\n".join(lines)
