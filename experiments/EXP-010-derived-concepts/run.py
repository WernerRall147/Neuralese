"""EXP-010: one pre-answer residual from a description, no answer list."""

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()

from neuralese.lab import packet

DEPTHS = ("early", "primary", "late")
CONTROLS = ("blank", "random", "swapped")


def sender_prompts(protocol):
    items = protocol["items"]
    answers = {item["answer"] for item in items}
    if not items or len(items) % 4 or len(answers) != len(items):
        raise ValueError("Expected distinct answers in groups of four")
    if any(not re.fullmatch(r"[a-z]+", word) for word in answers):
        raise ValueError("Each answer must be one lowercase English word")
    if protocol["sender"].count("{clue}") != 1 or any(len(item["clues"]) != 2 for item in items):
        raise ValueError("Expected one clue slot and two clues per concept")
    clues = [clue for item in items for clue in item["clues"]]
    if len({clue.strip().casefold() for clue in clues if clue.strip()}) != len(clues):
        raise ValueError("Clues must be distinct and nonempty")
    prompts = [protocol["sender"].format(clue=clue) for clue in clues]
    for text in [protocol["receiver"], *prompts]:
        if any(word in text.casefold() for word in answers):
            raise ValueError("An answer appears in a prompt")
    if any(clue.casefold() in protocol["receiver"].casefold() for clue in clues):
        raise ValueError("The receiver must not see a clue")
    return prompts


def donor_index(index):
    """Two adjacent rows per concept; rotate the concept within its four-item group."""
    start = index // 8 * 8
    return start + (index + 2) % 8


def capture(engine, prompt, layers, dtype, seed):
    """The only input specific to this message is the rendered clue prompt."""
    from neuralese.lab import behaviour

    ids = engine.encode(prompt)
    states = engine.forward(ids, collect=True, logits=None).states
    packets = {}
    for offset, name in enumerate(DEPTHS):
        layer = layers[name]
        residual = states[layer, -1]
        control = behaviour.random_vectors(residual, 1, seed + offset)[0]
        packets[name] = {}
        for channel, values in (("real", residual), ("random", control)):
            packed = packet.pack([values], model=engine.name, fingerprint=engine.fingerprint,
                                 layer=layer, dtype=dtype)
            packets[name][channel] = packet.to_compact(packed)
    return packets


def words(text, ended):
    line = re.split(r"[\r\n]", text, maxsplit=1)[0]
    complete = [match.group().lower() for match in re.finditer(r"[A-Za-z]+", line)
                if ended or match.end() < len(text)]
    first = complete[0] if complete else None
    if first in ("a", "an", "the"):
        return first, complete[1] if len(complete) > 1 else None
    return first, first


def generate(engine, ids, limit, wire=None):
    """Each Engine.generate call creates a fresh cache. No key or source IDs accompany a packet."""
    patches = None
    if wire is not None:
        import numpy as np

        received = packet.load(wire)
        layer = received["layer"]
        if (received["model"] != engine.name or not engine.fingerprint
                or received["fingerprint"] != engine.fingerprint or received["count"] != 1
                or received["dim"] != engine.d_model or not 0 < layer < engine.n_layers
                or received["dtype"] != "float16" or "note" in received):
            raise ValueError("Expected one unannotated float16 intermediate state from this checkpoint")
        vector = np.asarray(received["vectors"][0], dtype=np.float32)
        patches = {layer: {len(ids) - 1: (vector, "replace")}}
    steps = engine.generate(ids, max_new_tokens=limit, temperature=0.0, patches=patches, top_k=1)
    generated = [step["id"] for step in steps]
    ended = generated[-1] in engine.stop_ids
    text = engine.tokenizer.decode(generated[:-1] if ended else generated)
    first, relaxed = words(text, ended)
    return {"ids": generated, "text": text, "ended": ended, "first": first, "after_article": relaxed}


def run_model(engine, pin, protocol, prompts):
    info = engine.info()
    if any(info[key] != pin[key] for key in ("model", "revision", "fingerprint")):
        raise ValueError("Model name, revision or weights fingerprint differs from the protocol")
    layers = pin["layers"]
    if any(not 0 < layers[name] < engine.n_layers for name in DEPTHS):
        raise ValueError("Only intermediate layers may be transmitted")
    receiver = engine.encode(protocol["receiver"])
    sources = [engine.encode(prompt) for prompt in prompts]
    if engine.token_text(receiver[-1]) != ":" or any(ids[-1] != receiver[-1] for ids in sources):
        raise ValueError("The sender and receiver must end in the same colon token")
    limit = protocol["max_new_tokens"]
    trials = []
    for index, prompt in enumerate(prompts):
        seed = protocol["seed"] + len(DEPTHS) * index
        packets = capture(engine, prompt, layers, protocol["dtype"], seed)
        trials.append({"item": index // 2, "clue": index % 2, "position": len(sources[index]) - 1,
                       "swapped_from": donor_index(index), "packets": packets, "responses": {}})

    blank = generate(engine, receiver, limit)
    for depth in DEPTHS:
        print(f"{engine.name}: receiving at layer {layers[depth]}", file=sys.stderr, flush=True)
        for trial in trials:
            outputs = {name: generate(engine, receiver, limit, wire)
                       for name, wire in trial["packets"][depth].items()}
            trial["responses"][depth] = outputs
    for trial, ids in zip(trials, sources, strict=True):
        trial["direct"] = generate(engine, ids, limit)
    return {"engine": info, "receiver_ids": receiver, "blank": blank, "trials": trials}


def responses(model, row, depth):
    donor = model["trials"][row["swapped_from"]]
    return {"direct": row["direct"], **row["responses"][depth], "blank": model["blank"],
            "swapped": donor["responses"][depth]["real"]}


def summarize(model, items):
    trials = model["trials"]
    if [(row["item"], row["clue"]) for row in trials] != [
        (item, variant) for item in range(len(items)) for variant in range(2)
    ]:
        raise ValueError("Incomplete or reordered clue pairs")
    if any(row["swapped_from"] != donor_index(index) for index, row in enumerate(trials)):
        raise ValueError("Unexpected swap schedule")
    answers = [items[row["item"]]["answer"] for row in trials]
    totals = {}
    for depth in DEPTHS:
        cases = [responses(model, row, depth) for row in trials]
        scores = {}
        for name in ("direct", "real", *CONTROLS):
            exact = [case[name]["first"] == answer for case, answer in zip(cases, answers)]
            scores[name] = {
                "hits": sum(exact),
                "both": sum(left and right for left, right in zip(exact[::2], exact[1::2])),
                "after_article": sum(case[name]["after_article"] == answer
                                     for case, answer in zip(cases, answers)),
                "also_direct": sum(hit and case["direct"]["first"] == answer
                                   for hit, case, answer in zip(exact, cases, answers)),
            }
        totals[depth] = scores
    primary = totals["primary"]
    passed = (primary["real"]["both"] > 0
              and all(primary["real"]["hits"] > primary[name]["hits"] for name in CONTROLS))
    return {"trials": len(trials), "concepts": len(items), "depths": totals, "passed": passed}


def report(data):
    metadata = data["provenance"]
    protocol = metadata["protocol"]
    passed = all(model["summary"]["passed"] for model in data["models"].values())
    lines = ["# EXP-010: Derived concept results", "", "## Measured", "",
             f"Two-checkpoint prediction: **{'passed' if passed else 'failed'}**.", "",
             "Strict hits count the first complete word. Both counts concepts solved for both clues.",
             "Article allows one leading article. Shared hits use the direct-clue successes as denominator.",
             "The direct and blank baselines are reused at every depth."]
    for slug, model in data["models"].items():
        summary = model["summary"]
        layers = protocol["models"][slug]["layers"]
        lines.extend(["", f"## {slug}", "", f"Primary criterion: **{'passed' if summary['passed'] else 'failed'}**.",
                      "", "| Depth | Layer | Channel | Strict | Both | Article | Shared hits |",
                      "| --- | ---: | --- | ---: | ---: | ---: | ---: |"])
        for depth in ("primary", "early", "late"):
            scores = summary["depths"][depth]
            direct = scores["direct"]["hits"]
            for channel, result in scores.items():
                shared = f"{result['also_direct']}/{direct}" if direct else "n/a"
                lines.append(f"| {depth} | {layers[depth]} | {channel} | {result['hits']}/{summary['trials']} "
                             f"| {result['both']}/{summary['concepts']} | {result['after_article']}/{summary['trials']} "
                             f"| {shared} |")
        lines.extend(["", "### All primary trials", "", "A and B follow the clue order in protocol.json. "
                      "A dash means no complete word on the first line.", "",
                      "| Key | Clue | Direct | Real | Swapped | Random | Blank |",
                      "| --- | --- | --- | --- | --- | --- | --- |"])
        for row in model["trials"]:
            key = protocol["items"][row["item"]]["answer"]
            case = responses(model, row, "primary")
            values = [case[name]["first"] or "-" for name in ("direct", "real", "swapped", "random", "blank")]
            lines.append(f"| {key} | {'AB'[row['clue']]} | " + " | ".join(values) + " |")
    lines.extend(["", "## Provenance", "", "```json",
                  json.dumps({key: value for key, value in metadata.items() if key != "protocol"}, indent=2),
                  "```", "", "[Pinned protocol](protocol.json) and [raw packets and continuations](results.json).", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only the pinned cached checkpoints")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / name).exists() for name in ("results.json", "results.md")):
        parser.error("Use a fresh output directory to preserve prior evidence")
    text = (HERE / "protocol.json").read_text(encoding="utf-8")
    protocol = json.loads(text)
    prompts = sender_prompts(protocol)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    models = {}
    started = time.monotonic()
    for slug, pin in protocol["models"].items():
        engine = load_engine(pin["model"], pin["revision"], offline=args.offline)
        model = run_model(engine, pin, protocol, prompts)
        model["summary"] = summarize(model, protocol["items"])
        models[slug] = model
        del engine
    data = {"models": models, "provenance": {
        "protocol": protocol, "protocol_lf_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "toolkit_commit": commit, "checkpoints": protocol["models"], "temperature": 0,
        "python": platform.python_version(), "numpy": version("numpy"), "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }}
    markdown = report(data)
    for name, content in (("results.json", json.dumps(data, allow_nan=False) + "\n"), ("results.md", markdown)):
        with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as output:
            output.write(content)
    for slug, model in models.items():
        print(slug, model["summary"]["depths"]["primary"], "passed:", model["summary"]["passed"])
        first = responses(model, model["trials"][0], "primary")
        print("First clue:", json.dumps({key: value["text"] for key, value in first.items()}))
    print("Seconds:", data["provenance"]["seconds_including_loads"])


if __name__ == "__main__":
    main()