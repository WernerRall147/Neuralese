"""EXP-011: ask for an object's use with unmodified EXP-010 packets."""

import argparse
import hashlib
import json
import math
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

FIRST_ROW = 24
POSITIONS = ("answer", "description")
CONTROLS = ("blank", "random", "swapped")
CHANNELS = ("real", *CONTROLS, "word", "label", "clue")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_archive(source):
    path = HERE.parent / source["experiment"] / "results.json"
    text = path.read_text(encoding="utf-8")
    if digest(text) != source["results_lf_sha256"]:
        raise ValueError("EXP-010 archive differs from the pinned run")
    return json.loads(text)


def fixed_prompt(protocol):
    template = protocol["receiver"]
    if template.count("{input}") != 1 or tuple(protocol["positions"]) != POSITIONS:
        raise ValueError("Expected one placeholder and both fixed intervention sites")
    prompt = template.format(input=protocol["placeholder"])
    for item in protocol["items"]:
        if any(term in prompt.casefold() for term in (item["object"], item["use"], *item["related"])):
            raise ValueError("A name or use term appears in the packet prompt")
    return prompt


def receiver(engine, protocol):
    prompt = fixed_prompt(protocol)
    ids = engine.encode(prompt)
    prefix = engine.encode(protocol["receiver"].partition("{input}")[0] + protocol["placeholder"])
    if (ids[:len(prefix)] != prefix or len(prefix) >= len(ids) or engine.token_text(ids[-1]) != ":"
            or engine.token_text(prefix[-1]) != " " + protocol["placeholder"]):
        raise ValueError("Receiver must have a single placeholder token before the question and final colon")
    return ids, {"answer": len(ids) - 1, "description": len(prefix) - 1}


def source_rows(archive, protocol, slug):
    previous = archive["provenance"]["protocol"]
    saved = archive["models"][slug]
    depth = protocol["source"]["depth"]
    if depth != "primary" or len(protocol["items"]) != 8:
        raise ValueError("Expected the two preregistered groups at primary depth")
    rows = []
    for index in range(2 * len(protocol["items"])):
        number = FIRST_ROW + index
        prior = saved["trials"][number]
        original = previous["items"][number // 2]
        item = protocol["items"][index // 2]
        donor = index // 8 * 8 + (index + 2) % 8
        if (prior["item"] != number // 2 or prior["clue"] != index % 2
                or original["answer"] != item["object"] or prior["swapped_from"] != FIRST_ROW + donor):
            raise ValueError("EXP-010 object, clue or donor mismatch")
        clue = original["clues"][index % 2]
        wires = prior["packets"][depth]
        word = prior["responses"][depth]["real"]["first"]
        rows.append({
            "source_row": number, "swapped_from": donor, "clue": clue, "prior_word": word,
            "literal": item["use"] in re.findall(r"[a-z]+", clue.lower()), "word_fallback": word is None,
            "packets": wires, "sha256": {channel: digest(wire) for channel, wire in wires.items()},
        })
    return rows


def intervention(engine, wire, layer, position):
    import numpy as np

    received = packet.load(wire)
    if (not wire.startswith(packet.PREFIX) or "note" in received or received["count"] != 1
            or not engine.fingerprint or received["fingerprint"] != engine.fingerprint
            or received["model"] != engine.name or received["dim"] != engine.d_model
            or received["dtype"] != "float16" or not 0 < layer < engine.n_layers
            or received["layer"] != layer):
        raise ValueError("Incompatible EXP-010 packet")
    vector = np.asarray(received["vectors"][0], dtype=np.float32)
    return {layer: {position: (vector, "replace")}}


def words(text, ended):
    first_line = re.split(r"[\r\n]", text, maxsplit=1)[0]
    return [match.group().lower() for match in re.finditer(r"[A-Za-z]+", first_line)
            if ended or match.end() < len(text)]


def generate(engine, ids, limit, patches=None):
    """Return unrestricted generation and a separate unfiltered first-step readout."""
    steps = engine.generate(ids, max_new_tokens=limit, temperature=0.0, top_k=1, patches=patches)
    tokens = [step["id"] for step in steps]
    ended = tokens[-1] in engine.stop_ids
    text = engine.tokenizer.decode(tokens[:-1] if ended else tokens)
    complete = words(text, ended)
    logits = engine.forward(ids, patches=patches).logits
    if int(logits.argmax()) != tokens[0]:
        raise ValueError("First-step readout disagrees with greedy decoding")
    return {"ids": tokens, "text": text, "ended": ended, "first": complete[0] if complete else None}, logits


def use_tokens(engine, items):
    keys = {}
    for item in items:
        word = item["use"]
        ids = engine.encode(" " + word)
        if len(ids) != 1 or engine.token_text(ids[0]) != " " + word or ids[0] in keys.values():
            raise ValueError("Use keys must be distinct single tokens with a leading space")
        keys[word] = ids[0]
    return keys


def readout(generation, keys):
    import numpy as np

    from neuralese.lab.engine import log_softmax

    reply, logits = generation
    distribution = log_softmax(logits.astype(np.float64))
    reply["uses"] = {word: {"logp": float(distribution[token]),
                            "rank": 1 + int(np.count_nonzero(logits > logits[token]))}
                     for word, token in keys.items()}
    return reply


def run_model(engine, slug, archive, protocol):
    pin = archive["provenance"]["protocol"]["models"][slug]
    saved = archive["models"][slug]
    info = engine.info()
    if info != saved["engine"] or any(info[key] != pin[key] for key in ("model", "revision", "fingerprint")):
        raise ValueError("Checkpoint differs from EXP-010")
    ids, sites = receiver(engine, protocol)
    if ids[-1] != saved["receiver_ids"][-1] or protocol["temperature"] != 0:
        raise ValueError("Expected the original answer cue and greedy decoding")
    rows = source_rows(archive, protocol, slug)
    keys = use_tokens(engine, protocol["items"])
    layer = pin["layers"][protocol["source"]["depth"]]
    limit = protocol["max_new_tokens"]
    blank = readout(generate(engine, ids, limit), keys)
    for row in rows:
        row["responses"] = {}
        for site, position in sites.items():
            responses = {}
            for channel, wire in row["packets"].items():
                patches = intervention(engine, wire, layer, position)
                responses[channel] = readout(generate(engine, ids, limit, patches), keys)
            row["responses"][site] = responses

    text_runs = {protocol["placeholder"]: blank}
    for index, row in enumerate(rows):
        inputs = {"clue": row["clue"], "label": protocol["items"][index // 2]["object"],
                  "word": row["prior_word"] or protocol["placeholder"]}
        row["text"] = {}
        for channel, value in inputs.items():
            if value not in text_runs:
                prompt = protocol["receiver"].format(input=value)
                text_runs[value] = readout(generate(engine, engine.encode(prompt), limit), keys)
            row["text"][channel] = text_runs[value]
    return {"engine": info, "layer": layer, "receiver_ids": ids, "positions": sites,
            "use_tokens": keys, "blank": blank, "trials": rows}


def responses(model, index, site):
    row = model["trials"][index]
    donor = model["trials"][row["swapped_from"]]
    return {**row["responses"][site], "blank": model["blank"],
            "swapped": donor["responses"][site]["real"], **row["text"]}


def score(reply, item):
    complete = words(reply["text"], reply["ended"])
    first = complete[0] if complete else None
    line = " " + " ".join(complete) + " "
    key = item["use"]
    target = reply["uses"][key]["logp"]
    return {
        "strict": first == key,
        "mention": any(f" {phrase} " in line for phrase in (key, *item["related"])),
        "named": first == item["object"],
        "restricted": all(target > entry["logp"] for word, entry in reply["uses"].items() if word != key),
    }


def totals(cases, rows, items, indices):
    channels = {}
    for name, metrics in cases[0].items():
        channels[name] = {metric: sum(cases[index][name][metric] for index in indices) for metric in metrics}
    prior_named = [index for index in indices if rows[index]["prior_word"] == items[index // 2]["object"]]
    return {
        "trials": len(indices), "channels": channels, "prior_named": len(prior_named),
        "switches": sum(cases[index]["real"]["strict"] for index in prior_named),
        "word_fallbacks": sum(rows[index]["word_fallback"] for index in indices),
        "real_not_word": sum(cases[index]["real"]["strict"] and not cases[index]["word"]["strict"]
                             for index in indices),
    }


def summarize(model, items):
    rows = model["trials"]
    absent = [index for index, row in enumerate(rows) if not row["literal"]]
    literal = [index for index, row in enumerate(rows) if row["literal"]]
    compass = 2 * next(index for index, item in enumerate(items) if item["object"] == "compass")
    if len(absent) != 12 or len(literal) != 4 or compass not in absent or compass + 1 not in literal:
        raise ValueError("Unexpected use-key exposure split")
    groups = {"absent": absent, "literal": literal, "all": range(len(rows))}
    summary = {}
    for site in POSITIONS:
        cases = [{channel: score(reply, items[index // 2])
                  for channel, reply in responses(model, index, site).items()} for index in range(len(rows))]
        summary[site] = {group: totals(cases, rows, items, indices) for group, indices in groups.items()}
    primary = summary["answer"]["absent"]["channels"]
    probe = responses(model, compass, "answer")
    hits = {name: score(reply, items[compass // 2])["strict"] for name, reply in probe.items()}
    summary["compass_a"] = hits["real"] and not any(hits[name] for name in CONTROLS)
    summary["passed"] = summary["compass_a"] and all(
        primary["real"]["strict"] > primary[name]["strict"] for name in CONTROLS)
    return summary


def report(data):
    provenance = data["provenance"]
    items = provenance["protocol"]["items"]
    passed = all(model["summary"]["passed"] for model in data["models"].values())
    lines = ["# EXP-011: Use questions on the same packets", "", "## Measured", "",
             f"Two-checkpoint prediction: **{'passed' if passed else 'failed'}**.", "",
             "Answer = primary final colon. Description = earlier placeholder diagnostic.",
             "Absent and literal refer to the canonical use word in the original sender clue.",
             "Word = prior first word alone (blank if missing), label = correct object name, clue = full clue.",
             "A dash denotes no complete first-line word. Only strict generation counts for the prediction."]
    for slug, model in data["models"].items():
        summary = model["summary"]
        primary = summary["answer"]["absent"]
        lines.extend(["", f"## {slug}", "",
                      f"Layer {model['layer']}/{model['engine']['layers']}. "
                      f"Primary prediction: **{'passed' if summary['passed'] else 'failed'}**.", "",
                      f"Of {primary['trials']} absent-key trials, {primary['prior_named']} previously named the object; "
                      f"{primary['switches']} of those now gave its use. Real but not word-only hits: "
                      f"{primary['real_not_word']}. Word-only fallbacks to blank: {primary['word_fallbacks']}.", "",
                      "### Compass", "", "A did not contain navigation. B did. Probabilities and ranks refer to the",
                      "space-prefixed lowercase token for navigation over the full vocabulary.", "",
                      "| Clue | Channel | Answer word | p | Rank | Description word | p | Rank |",
                      "| --- | --- | --- | ---: | ---: | --- | ---: | ---: |"])
        for index, row in enumerate(model["trials"]):
            item = items[index // 2]
            if item["object"] != "compass":
                continue
            for channel in CHANNELS:
                cells = ["AB"[index % 2], channel]
                for site in POSITIONS:
                    reply = responses(model, index, site)[channel]
                    entry = reply["uses"][item["use"]]
                    cells.extend([reply["first"] or "-", f"{math.exp(entry['logp']):.6g}", str(entry["rank"])])
                lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "### Scores", "",
                      "Mention includes the fixed related phrases. Named means the object itself was the first word.",
                      "Best of eight is a restricted offline ranking, not the generated answer.", "",
                      "| Site | Key | Channel | Strict | Mention | Named | Best of eight |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for site in POSITIONS:
            for group, totals_for_group in summary[site].items():
                for name in CHANNELS:
                    result = totals_for_group["channels"][name]
                    values = [f"{result[key]}/{totals_for_group['trials']}"
                              for key in ("strict", "mention", "named", "restricted")]
                    lines.append(f"| {site} | {group} | {name} | " + " | ".join(values) + " |")
        lines.extend(["", "### First words by source row", "",
                      "| Row | Object | Use | Literal | EXP-010 | Real | Blank | Random | Swapped | Word | Label | Clue | Earlier real |",
                      "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for index, row in enumerate(model["trials"]):
            item = items[index // 2]
            primary_outputs = responses(model, index, "answer")
            cells = [str(row["source_row"]), item["object"], item["use"], "yes" if row["literal"] else "no",
                     row["prior_word"] or "-"]
            cells.extend(primary_outputs[name]["first"] or "-" for name in CHANNELS)
            cells.append(row["responses"]["description"]["real"]["first"] or "-")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Provenance", "", "```json",
                  json.dumps({key: value for key, value in provenance.items() if key != "protocol"}, indent=2),
                  "```", "", "[Frozen protocol](protocol.json) and [packets, continuations and readouts](results.json).", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached checkpoints only")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / name).exists() for name in ("results.md", "results.json")):
        parser.error("Choose a fresh output directory to preserve prior evidence")
    text = (HERE / "protocol.json").read_text(encoding="utf-8")
    protocol = json.loads(text)
    archive = load_archive(protocol["source"])
    previous = archive["provenance"]["protocol"]
    pins = previous["models"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    models = {}
    started = time.monotonic()
    for slug, pin in pins.items():
        print(f"{slug}: replaying archived packets and text controls", file=sys.stderr, flush=True)
        engine = load_engine(pin["model"], pin["revision"], offline=args.offline)
        model = run_model(engine, slug, archive, protocol)
        model["summary"] = summarize(model, protocol["items"])
        models[slug] = model
        del engine
    data = {"models": models, "provenance": {
        "protocol": protocol, "protocol_lf_sha256": digest(text), "protocol_commit": "95e5c38e114b471c9ca8d3d29bb62c3e5895f097",
        "toolkit_commit": commit, "checkpoints": pins, "source_seed": previous["seed"],
        "source_sender": previous["sender"], "receiver": fixed_prompt(protocol), "temperature": protocol["temperature"],
        "python": platform.python_version(), "numpy": version("numpy"), "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }}
    for name, content in (("results.json", json.dumps(data, allow_nan=False) + "\n"), ("results.md", report(data))):
        with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as output:
            output.write(content)
    for slug, model in models.items():
        print(slug, "passed:", model["summary"]["passed"], "primary:", model["summary"]["answer"]["absent"])
        for site in POSITIONS:
            print(site, "compass A:", json.dumps({name: reply["text"] for name, reply in responses(model, 8, site).items()}))
    print("Seconds:", data["provenance"]["seconds_including_loads"])


if __name__ == "__main__":
    main()
