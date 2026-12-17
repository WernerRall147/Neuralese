"""EXP-009: reconstruct single words without a candidate list."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()

import numpy as np

from neuralese.lab import behaviour, packet
from neuralese.lab.engine import Cache, log_softmax

VECTORS = ("expected", "residual", "random")
CHANNELS = ("text", *VECTORS, "blank")


def prompts(protocol):
    return {
        name: (protocol["instruction"] if name == "instruction" else "")
        + "".join(protocol["example"].format(word=word) for word in pair) + protocol["listener"]
        for name, pair in protocol["examples"].items()
    }


def send(engine, template, token, layer, dtype, seed):
    """Only the sender receives the target token. No candidate vocabulary is supplied."""
    prefix, suffix = behaviour.split_template(template)
    before = engine.encode(prefix)
    ids = before + [token] + engine.tokenizer.encode(suffix, special=False)
    result = engine.forward(ids, collect=True)
    residual = result.states[layer, len(before)]
    probabilities = np.exp(log_softmax(result.logits.astype(np.float64))).astype(np.float32)
    expected = probabilities @ engine.embed[:engine.output_size]
    random = behaviour.random_vectors(residual, 1, seed)[0]
    messages = {}
    for name, values in (("expected", expected), ("residual", residual), ("random", random)):
        packed = packet.pack([values], model=engine.name, fingerprint=engine.fingerprint,
                             layer=0 if name == "expected" else layer, dtype=dtype)
        messages[name] = packet.to_compact(packed)
    return messages


def first_word(text, ended):
    """Do not credit an unfinished word at the generation cap or any later line."""
    line = re.split(r"[\r\n]", text, maxsplit=1)[0]
    match = re.search(r"[A-Za-z]+", line)
    if match and (ended or match.end() < len(text)):
        return match.group().lower()
    return None


def receive(engine, template, slot, limit, wire=None):
    """Greedy decoding from the complete distribution, before any target is scored."""
    prefix, suffix = behaviour.split_template(template)
    before = engine.encode(prefix)
    ids = before + [slot] + engine.tokenizer.encode(suffix, special=False)
    patches = None
    if wire is not None:
        message = packet.load(wire)
        if (message["model"] != engine.name or message["fingerprint"] != engine.fingerprint
                or message["count"] != 1 or message["dim"] != engine.d_model
                or message["layer"] > engine.n_layers):
            raise ValueError("Incompatible sender packet")
        values = np.asarray(message["vectors"][0], dtype=np.float32)
        patches = {message["layer"]: {len(before): (values, "replace")}}
    cache = Cache(engine.n_layers)
    logits = engine.forward(ids, cache=cache, patches=patches).logits
    logprobs = log_softmax(logits.astype(np.float64))
    generated = []
    for step in range(limit):
        if step:
            logits = engine.forward([generated[-1]], cache=cache).logits
        token = int(np.argmax(logits))
        generated.append(token)
        ended = token in engine.stop_ids
        text = engine.tokenizer.decode(generated[:-1] if ended else generated)
        word = first_word(text, ended)
        if word or ended or "\n" in text or "\r" in text:
            break
    return logprobs, {"top_id": generated[0], "top_token": engine.token_text(generated[0]),
                      "generated_ids": generated, "generated": text, "word": word}


def score(response, target_id, english=None):
    logprobs, output = response
    score_at_target = logprobs[target_id]
    rank = (1 + np.count_nonzero(logprobs > score_at_target)
            + np.count_nonzero(logprobs[:target_id] == score_at_target))
    metrics = {**output, "target_p": float(np.exp(score_at_target)), "rank": int(rank)}
    if english is not None:
        metrics["kl_bits"] = max(0.0, float(behaviour.kl_bits(logprobs, english)))
    return metrics


def check_inputs(protocol, archive):
    previous = archive["provenance"]["protocol"]
    if protocol["models"] != previous["models"] or protocol["calibration"] != previous["calibration"]:
        raise ValueError("Checkpoint or calibration split differs from EXP-008")
    dictionary = json.loads((ROOT / "dictionary" / "smollm2-135m.json").read_bytes())
    original = json.loads((HERE.parent / "EXP-007-hidden-card" / "protocol.json").read_bytes())
    seen = set(dictionary["protocol"]["vocabulary"] + original["labels"] + previous["validation"])
    demos = {word for pair in protocol["examples"].values() for word in pair}
    calibration = set(protocol["calibration"])
    targets = set(protocol["targets"])
    if (len(targets) != len(protocol["targets"]) or targets & (seen | demos | calibration)
            or demos & (calibration | set(previous["validation"])) or protocol["placeholder"] in targets | demos | calibration):
        raise ValueError("Test labels, calibration, examples and placeholder must be disjoint")
    for template in [*protocol["senders"].values(), *prompts(protocol).values()]:
        behaviour.split_template(template)
        if "{cards}" in template or any(re.search(rf"\b{word}\b", template, re.I) for word in targets):
            raise ValueError("Unexpected test label or card list in template")
    return sorted(targets | demos | calibration | set(previous["validation"]) | {protocol["placeholder"]})


def checkpoint(pin, words, offline):
    engine = load_engine(pin["model"], pin["revision"], offline=offline)
    if any(engine.info()[key] != expected for key, expected in pin.items()):
        raise ValueError("Wrong model, revision or fingerprint")
    tokens = {word: behaviour.single_token(engine, word) for word in words}
    if len(set(tokens.values())) != len(words):
        raise ValueError("All task words need distinct token IDs")
    return engine, tokens


def historical_check(engine, protocol, tokens, archived):
    """Same ordered English messages as EXP-008, never restrict the output scores."""
    variants = prompts(protocol)
    rows = []
    for source in archived:
        cards = source["cards"]
        target = cards[source["target"]]
        prefix = protocol["bridge_prefix"].format(cards=", ".join(cards))
        outputs = {}
        for name, template in variants.items():
            ids = engine.encode(prefix + template.format(target))
            logits = engine.forward(ids).logits
            top = int(logits.argmax())
            result = {"top_id": top, "top_token": engine.token_text(top)}
            outputs[name] = score((log_softmax(logits.astype(np.float64)), result), tokens[target])
        if source["target_id"] != tokens[target] or outputs["red_blue"]["top_id"] != source["top_id"]:
            raise ValueError("The archived EXP-008 case did not reproduce")
        rows.append({"cards": cards, "target": target, "outputs": outputs})
    return rows


def calibrate(engine, protocol, tokens):
    return {name: [score(receive(engine, prompt, tokens[word], protocol["max_new_tokens"]), tokens[word])
                   for word in protocol["calibration"]] for name, prompt in prompts(protocol).items()}


def choose(protocol, calibration):
    counts = {slug: {name: sum(item["rank"] == 1 for item in rows) for name, rows in scores.items()}
              for slug, scores in calibration.items()}

    def key(name):
        hits = [model[name] for model in counts.values()]
        return min(hits), sum(hits)

    selected = max(protocol["examples"], key=key)
    return {"calibration": counts, "selected": selected,
            "passed": key(selected)[0] >= protocol["minimum_calibration_hits"]}


def reconstruct(engine, protocol, tokens):
    targets = protocol["targets"]
    slot = tokens[protocol["placeholder"]]
    limit = protocol["max_new_tokens"]
    messages = {}
    for context_index, (context, template) in enumerate(protocol["senders"].items()):
        base_seed = protocol["seed"] + context_index * len(targets)
        messages[context] = {word: send(engine, template, tokens[word], protocol["layer"],
                                        protocol["dtype"], base_seed + index)
                             for index, word in enumerate(targets)}
    rows = []
    for variant, prompt in prompts(protocol).items():
        print(f"{engine.name}: {variant}", file=sys.stderr, flush=True)
        blank = receive(engine, prompt, slot, limit)
        for word in targets:
            token = tokens[word]
            written = receive(engine, prompt, token, limit)
            for context, sent in messages.items():
                channels = {"text": score(written, token, written[0]), "blank": score(blank, token, written[0])}
                for channel, wire in sent[word].items():
                    response = receive(engine, prompt, slot, limit, wire)
                    channels[channel] = score(response, token, written[0])
                rows.append({"prompt": variant, "context": context, "target": word, "channels": channels})
    return {"messages": messages, "trials": rows}


def summarize_bridge(rows, protocol, tokens):
    misses = [row for row in rows if row["outputs"]["red_blue"]["rank"] != 1]
    variants = {}
    for name, pair in protocol["examples"].items():
        answers = [row["outputs"][name] for row in rows]
        variants[name] = {
            "correct": sum(item["rank"] == 1 for item in answers),
            "target_p": fmean(item["target_p"] for item in answers),
            "first": sum(item["top_id"] == tokens[pair[0]] for item in answers) if pair else None,
            "last": sum(item["top_id"] == tokens[pair[-1]] for item in answers) if pair else None,
            "misses_now_last": (sum(row["outputs"][name]["top_id"] == tokens[pair[-1]] for row in misses)
                                if pair else None),
            "misses_now_blue": sum(row["outputs"][name]["top_id"] == tokens["blue"] for row in misses),
        }
    contrasts = ("blue_red", "red_pen")
    return {"trials": len(rows), "misses": len(misses), "variants": variants,
            "follows_last": all(variants[name]["misses_now_last"] * 2 > len(misses) for name in contrasts)}


def summarize_trials(rows, protocol, tokens):
    results = {}
    for name, pair in protocol["examples"].items():
        results[name] = {}
        for context in protocol["senders"]:
            subset = [row for row in rows if row["prompt"] == name and row["context"] == context]
            channels = {}
            for key in CHANNELS:
                values = [row["channels"][key] for row in subset]
                channels[key] = {
                    "exact": sum(item["rank"] == 1 for item in values),
                    "words": sum(row["channels"][key]["word"] == row["target"] for row in subset),
                    "target_p": fmean(item["target_p"] for item in values),
                    "kl_bits": fmean(item["kl_bits"] for item in values),
                    "first": sum(item["top_id"] == tokens[pair[0]] for item in values) if pair else None,
                    "last": sum(item["top_id"] == tokens[pair[-1]] for item in values) if pair else None,
                }
            controls = [channels["blank"], channels["random"]]
            results[name][context] = {
                "trials": len(subset), "channels": channels,
                "beats_exact": all(channels["residual"]["exact"] > control["exact"] for control in controls),
                "beats_kl": all(channels["residual"]["kl_bits"] < control["kl_bits"] for control in controls),
            }
    return results


def summarize(data):
    protocol = data["provenance"]["protocol"]
    summary = choose(protocol, {slug: model["calibration"] for slug, model in data["models"].items()})
    summary["models"] = {
        slug: {"bridge": summarize_bridge(model["bridge"], protocol, model["tokens"]),
               "reconstruction": summarize_trials(model["trials"], protocol, model["tokens"])}
        for slug, model in data["models"].items()
    }
    return summary


def report(data):
    summary = data["summary"]
    protocol = data["provenance"]["protocol"]
    selected = summary["selected"]
    status = "pass" if summary["passed"] else "fail; exploratory only"
    lines = ["# EXP-009: Open-vocabulary reconstruction", "", "## Measured", "",
             f"English calibration: `{selected}` ({status}). All scores use the full vocabulary.", "",
             "| Model | Prompt | Calibration hits |", "| --- | --- | ---: |"]
    for slug, counts in summary["calibration"].items():
        for name, count in counts.items():
            lines.append(f"| {slug} | {name} | {count}/{len(protocol['calibration'])} |")
    for slug, model in summary["models"].items():
        bridge = model["bridge"]
        lines.extend(["", f"## {slug}: original list present", "",
                      f"Original misses: {bridge['misses']}/{bridge['trials']}. Both final-example majorities: "
                      f"{'yes' if bridge['follows_last'] else 'no'}. The last two columns use only those misses.", "",
                      "| Examples | Hits | Mean target p | First | Last | Now last | Now blue |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, counts in bridge["variants"].items():
            labels = [str(counts[key]) if counts[key] is not None else 'n/a'
                      for key in ("first", "last", "misses_now_last", "misses_now_blue")]
            lines.append(f"| {name} | {counts['correct']}/{bridge['trials']} | {counts['target_p']:.6f} | "
                         + " | ".join(labels) + " |")
        lines.extend(["", f"## {slug}: no list", "",
                      "Exact = next token ID. Word = first complete generated word. KL(channel || English) in bits.",
                      "First and last count exact matches to the demonstration tokens. English and blank are reused",
                      "across sender contexts. The locked prompt appears first."])
        scores = model["reconstruction"]
        for name in [selected, *(key for key in scores if key != selected)]:
            lines.extend(["", f"### {name}", "",
                          "| Context | Channel | Exact | Word | Mean target p | Mean KL | First | Last |",
                          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for context, results in scores[name].items():
                count = results["trials"]
                for key, row in results["channels"].items():
                    demo = f"{row['first']} | {row['last']}" if row['first'] is not None else "n/a | n/a"
                    lines.append(f"| {context} | {key} | {row['exact']}/{count} | {row['words']}/{count} "
                                 f"| {row['target_p']:.6f} | {row['kl_bits']:.6f} | {demo} |")
            if name == selected:
                for context, values in scores[name].items():
                    exact = 'yes' if values['beats_exact'] else 'no'
                    closer = 'yes' if values['beats_kl'] else 'no'
                    lines.extend(["", f"Residual beats both controls ({context}): exact {exact}; lower KL {closer}."])
    lines.extend(["", "## Provenance", "", "```json", json.dumps(data["provenance"], indent=2),
                  "```", "", "[Raw trials, responses and wire messages](results.json)", ""])
    return "\n".join(lines)


def run(protocol, archive, offline):
    words = check_inputs(protocol, archive)
    models = {}
    for slug, pin in protocol["models"].items():
        print(f"Historical check and calibration: {slug}", file=sys.stderr, flush=True)
        engine, tokens = checkpoint(pin, words, offline)
        archived = archive["models"][slug]["examples"]["full_vocabulary"]["trials"]
        models[slug] = {"tokens": tokens, "engine": engine.info(),
                        "bridge": historical_check(engine, protocol, tokens, archived),
                        "calibration": calibrate(engine, protocol, tokens)}
        del engine
    decision = choose(protocol, {slug: model["calibration"] for slug, model in models.items()})
    print(f"Locked before reconstruction: {decision}", file=sys.stderr, flush=True)
    for slug, pin in protocol["models"].items():
        engine, tokens = checkpoint(pin, words, offline)
        models[slug].update(reconstruct(engine, protocol, tokens))
        del engine
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only pinned weights already in the cache")
    parser.add_argument("--output-dir", type=Path, required=True, help="New results.json and results.md location")
    args = parser.parse_args()
    outputs = [args.output_dir / name for name in ("results.json", "results.md")]
    if any(path.exists() for path in outputs):
        parser.error("Use a new output directory to preserve earlier runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    archive = (HERE.parent / "EXP-008-listener-calibration" / "order.json").read_text(encoding="utf-8")
    started = time.monotonic()
    models = run(protocol, json.loads(archive), args.offline)
    data = {"models": models, "provenance": {
        "toolkit_commit": commit, "protocol": protocol,
        "exp008_order_lf_sha256": hashlib.sha256(archive.encode()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }}
    data["summary"] = summarize(data)
    markdown = report(data)
    outputs[0].write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    outputs[1].write_text(markdown, encoding="utf-8", newline="\n")
    for slug, model in data["summary"]["models"].items():
        print(slug, "historical replay", model["bridge"])
        print(slug, "selected listener", model["reconstruction"][data["summary"]["selected"]])
    print("Seconds:", data["provenance"]["seconds_including_loads"])


if __name__ == "__main__":
    main()
