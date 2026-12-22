"""EXP-013: cross written-word and pre-answer states with two frozen injection sites."""

import argparse
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "EXP-012-use-calibration"
sys.path.insert(0, str(ROOT))

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()

from neuralese.lab import packet

spec = importlib.util.spec_from_file_location("use_calibration", BASELINE / "run.py")
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)
reuse = calibration.reuse
CONTROLS = ("blank", "self", "random", "swapped")


def frozen_inputs(protocol):
    lock = calibration.checked_json(BASELINE / "calibration.json", protocol["calibration_lf_sha256"])
    prior = calibration.checked_json(BASELINE / "results.json", protocol["results_lf_sha256"])
    slug = protocol["checkpoint"]
    frozen = lock["models"][slug]
    model = prior["models"][slug]
    meta = prior["provenance"]
    if (not frozen["qualified"] or frozen["winner"] != "activity"
            or meta["calibration_lf_sha256"] != protocol["calibration_lf_sha256"]
            or any(frozen[key] != model[key] for key in ("engine", "receiver_ids", "positions"))
            or protocol["positions"] != frozen["positions"] or protocol["layer"] != model["layer"]
            or protocol["sources"] != ["word", "colon"] or protocol["dtype"] != "float16"
            or meta["temperature"] != 0 or meta["max_new_tokens"] != 12):
        raise ValueError("Expected the unmodified qualified EXP-012 receiver")
    items = meta["items"]
    expected = [row["swapped_from"] // 2 for row in model["trials"][::2]]
    if len(items) != 8 or protocol["donors"] != expected:
        raise ValueError("Expected the original eight objects and cyclic donors")
    receiver = {"receiver": frozen["template"], "items": items, "placeholder": "unknown",
                "positions": list(reuse.POSITIONS), "max_new_tokens": meta["max_new_tokens"]}
    return receiver, model


def written_input(engine, template, name, receiver_ids, sites):
    prefix = engine.encode(template.partition("{input}")[0] + name)
    ids = engine.encode(template.format(input=name))
    start = sites["description"]
    if (ids[:len(prefix)] != prefix or prefix[:start] != receiver_ids[:start]
            or engine.tokenizer.decode(prefix[start:]) != " " + name
            or ids[len(prefix):] != receiver_ids[start + 1:] or engine.token_text(ids[-1]) != ":"):
        raise ValueError("The name must occupy the placeholder span before the fixed suffix")
    return ids, {"word": len(prefix) - 1, "colon": len(ids) - 1}


def capture(engine, ids, layer, positions):
    states = engine.forward(ids, collect=True, logits=None).states[layer]
    return {source: states[position].copy() for source, position in positions.items()}


def wire(engine, layer, vector):
    packed = packet.pack([vector], model=engine.name, fingerprint=engine.fingerprint,
                         layer=layer, dtype="float16")
    return packet.to_compact(packed)


def make_packets(engine, layer, vector, seed):
    from neuralese.lab import behaviour

    random = behaviour.random_vectors(vector, 1, seed)[0]
    return {"real": wire(engine, layer, vector), "random": wire(engine, layer, random)}


def receive(engine, ids, layer, position, message, limit, keys):
    patches = reuse.intervention(engine, message, layer, position)
    return reuse.readout(reuse.generate(engine, ids, limit, patches), keys)


def run_model(engine, protocol, receiver, prior):
    ids, sites = reuse.receiver(engine, receiver)
    layer = protocol["layer"]
    limit = receiver["max_new_tokens"]
    keys = reuse.use_tokens(engine, receiver["items"])
    if (engine.info() != prior["engine"] or ids != prior["receiver_ids"] or sites != protocol["positions"]
            or keys != prior["use_tokens"] or layer != prior["layer"]):
        raise ValueError("Checkpoint, prompt tokens, sites or use tokens changed since EXP-012")
    rows = []
    compass_states = None
    for index, item in enumerate(receiver["items"]):
        source_ids, positions = written_input(engine, receiver["receiver"], item["object"], ids, sites)
        states = capture(engine, source_ids, layer, positions)
        packets = {name: make_packets(engine, layer, states[name], protocol["seed"] + 2 * index + offset)
                   for offset, name in enumerate(protocol["sources"])}
        rows.append({"source_ids": source_ids, "source_positions": positions, "packets": packets,
                     "swapped_from": protocol["donors"][index], "responses": {}})
        if item["object"] == protocol["primary"]["object"]:
            compass_states = states
    if compass_states is None:
        raise ValueError("Missing primary object")

    blank = reuse.readout(reuse.generate(engine, ids, limit), keys)
    if blank["ids"] != prior["blank"]["ids"]:
        raise ValueError("Blank receiver failed to reproduce EXP-012")
    for index, row in enumerate(rows):
        written = reuse.readout(reuse.generate(engine, row["source_ids"], limit), keys)
        if any(written["ids"] != previous["text"]["label"]["ids"]
               for previous in prior["trials"][2 * index:2 * index + 2]):
            raise ValueError(f"Written control {index} failed to reproduce EXP-012")
        row["written"] = written

    self_controls = {}
    for site, vector in capture(engine, ids, layer, sites).items():
        message = wire(engine, layer, vector)
        self_controls[site] = {"packet": message, "reply": receive(engine, ids, layer, sites[site], message, limit, keys)}
    for index, row in enumerate(rows):
        for source, messages in row["packets"].items():
            row["responses"][source] = {}
            for site, position in sites.items():
                replies = {name: receive(engine, ids, layer, position, message, limit, keys)
                           for name, message in messages.items()}
                if receiver["items"][index]["object"] == protocol["primary"]["object"]:
                    patches = {layer: {position: (compass_states[source], "replace")}}
                    replies["unrounded"] = reuse.readout(reuse.generate(engine, ids, limit, patches), keys)
                row["responses"][source][site] = replies
    return {"blank": blank, "self": self_controls, "trials": rows}


def responses(data, index, source, site):
    row = data["trials"][index]
    donor = data["trials"][row["swapped_from"]]
    cell = row["responses"][source][site]
    return {"real": cell["real"], "blank": data["blank"], "self": data["self"][site]["reply"],
            "random": cell["random"], "swapped": donor["responses"][source][site]["real"]}


def cell_scores(data, items, source, site):
    totals = {channel: {key: 0 for key in ("strict", "accepted", "named", "agreement", "among_written")}
              for channel in ("real", *CONTROLS)}
    for index, (item, row) in enumerate(zip(items, data["trials"], strict=True)):
        written = row["written"]
        eligible = calibration.leading_use(written, item)["accepted"]
        for name, reply in responses(data, index, source, site).items():
            score = calibration.leading_use(reply, item)
            totals[name]["strict"] += score["strict"]
            totals[name]["accepted"] += score["accepted"]
            totals[name]["named"] += reply["first"] == item["object"]
            totals[name]["agreement"] += written["first"] is not None and reply["first"] == written["first"]
            totals[name]["among_written"] += eligible and score["accepted"]
    return totals


def summarize(data, protocol, items):
    probe = protocol["primary"]
    compass = next(index for index, item in enumerate(items) if item["object"] == probe["object"])
    if items[compass]["use"] != probe["use"] or probe["source"] != "word" or probe["site"] != "answer":
        raise ValueError("Unexpected primary question")
    if [row["swapped_from"] for row in data["trials"]] != protocol["donors"]:
        raise ValueError("Unexpected swap schedule")
    written = calibration.score_set(items, [row["written"] for row in data["trials"]])
    cells, decisions = {}, {}
    for source in protocol["sources"]:
        cells[source] = {site: cell_scores(data, items, source, site) for site in protocol["positions"]}
        scores = cells[source][probe["site"]]
        replies = responses(data, compass, source, probe["site"])
        compass_hit = replies["real"]["first"] == probe["use"]
        controls_miss = all(replies[name]["first"] != probe["use"] for name in CONTROLS)
        beats_controls = all(scores["real"]["accepted"] > scores[name]["accepted"] for name in CONTROLS)
        decisions[source] = {"compass_hit": compass_hit, "controls_miss": controls_miss,
                             "beats_controls": beats_controls, "passed": compass_hit and controls_miss and beats_controls}
    return {"written": written, "cells": cells, "decisions": decisions}


def report(data):
    meta = data["provenance"]
    protocol, items = meta["protocol"], meta["items"]
    summary = data["summary"]
    written = summary["written"]
    probe = protocol["primary"]
    index = next(number for number, item in enumerate(items) if item["object"] == probe["object"])
    compass = data["trials"][index]
    lines = ["# EXP-013: Written-word injection and positive control", "", "## Measured", "",
             f"Written names: {calibration.ratio(written)} accepted, {calibration.ratio(written, 'strict')} strict.",
             "The written and blank token IDs reproduced the frozen EXP-012 baselines.", ""]
    for source, decision in summary["decisions"].items():
        label = "Primary" if source == probe["source"] else "Positive control"
        lines.append(f"- {label} ({source} to answer): **{'passed' if decision['passed'] else 'failed'}**.")
    lines.extend(["", "## Compass", "", f"Written first word: `{compass['written']['first']}`. "
                  "Rank and probability refer to the lowercase space-prefixed navigation token among all tokens.",
                  "A dash means no complete word on the first line. Unrounded is the float32 diagnostic.", "",
                  "| Source | Site | Real | Unrounded | Blank | Self | Random | Swapped | Rank | Probability |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |"])
    for source, sites in summary["cells"].items():
        for site in sites:
            replies = responses(data, index, source, site)
            replies["unrounded"] = compass["responses"][source][site]["unrounded"]
            values = [replies[key]["first"] or "-" for key in ("real", "unrounded", *CONTROLS)]
            entry = replies["real"]["uses"][probe["use"]]
            lines.append(f"| {source} | {site} | " + " | ".join(values) +
                         f" | {entry['rank']} | {math.exp(entry['logp']):.6g} |")
    lines.extend(["", "## All objects", "",
                  "Each object counts once. Accepted is a leading use or preregistered phrase. Strict requires",
                  "the canonical use first. Named counts the object name first. Agreement counts the written",
                  "first word even if incorrect. Conditional restricts accepted hits to written successes.", "",
                  "| Source | Site | Channel | Accepted | Strict | Named | Agreement | Conditional |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for source, sites in summary["cells"].items():
        for site, channels in sites.items():
            for channel, counts in channels.items():
                values = [f"{counts[key]}/{len(items)}" for key in ("accepted", "strict", "named", "agreement")]
                conditional = f"{counts['among_written']}/{written['accepted']}" if written["accepted"] else "n/a"
                lines.append(f"| {source} | {site} | {channel} | " + " | ".join([*values, conditional]) + " |")
    lines.extend(["", "## First words", "",
                  "Source indices are zero-based. Answer is the receiver's final colon; description is its placeholder.", "",
                  "| Object | Use | Word index | Colon index | Written | Word to answer | Colon to answer | Word to description | Colon to description |",
                  "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |"])
    for item, row in zip(items, data["trials"], strict=True):
        positions = row["source_positions"]
        values = [item["object"], item["use"], str(positions["word"]), str(positions["colon"]), row["written"]["first"] or "-"]
        values.extend(row["responses"][source][site]["real"]["first"] or "-"
                      for site in reuse.POSITIONS for source in protocol["sources"])
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "## Provenance", "", "```json",
                  json.dumps({key: value for key, value in meta.items() if key not in ("items", "receiver_ids")}, indent=2),
                  "```", "", "[Protocol](protocol.json) and [raw packets, continuations and use scores](results.json).", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="Use the pinned local checkpoint only")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / name).exists() for name in ("results.json", "results.md")):
        parser.error("Choose a new output directory to preserve previous evidence")
    text = (HERE / "protocol.json").read_text(encoding="utf-8")
    protocol = json.loads(text)
    receiver, prior = frozen_inputs(protocol)
    pin = prior["engine"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    started = time.monotonic()
    engine = load_engine(pin["model"], pin["revision"], offline=args.offline)
    data = run_model(engine, protocol, receiver, prior)
    data["summary"] = summarize(data, protocol, receiver["items"])
    data["provenance"] = {
        "protocol": protocol, "protocol_lf_sha256": reuse.digest(text),
        "protocol_commit": "fe36f988e47547e6b35b3756ffa8bd135e60e7c3", "toolkit_commit": commit,
        "engine": engine.info(), "items": receiver["items"], "template": receiver["receiver"],
        "receiver": reuse.fixed_prompt(receiver), "receiver_ids": prior["receiver_ids"],
        "use_tokens": prior["use_tokens"], "temperature": 0, "max_new_tokens": receiver["max_new_tokens"],
        "python": platform.python_version(), "numpy": version("numpy"), "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }
    raw = json.dumps(data, allow_nan=False) + "\n"
    markdown = report(data)
    for name, content in (("results.json", raw), ("results.md", markdown)):
        with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as output:
            output.write(content)
    print(markdown.partition("## Provenance")[0])
    print("LF SHA-256:", reuse.digest(raw), "Seconds:", data["provenance"]["seconds_including_loads"])


if __name__ == "__main__":
    main()
