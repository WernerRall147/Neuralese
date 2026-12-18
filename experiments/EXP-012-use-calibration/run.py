"""EXP-012: qualify a written-use receiver, then replay unchanged EXP-010 packets."""

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "EXP-011-packet-reuse"
sys.path.insert(0, str(ROOT))

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()

spec = importlib.util.spec_from_file_location("packet_reuse", BASELINE / "run.py")
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)


def checked_json(path, expected):
    text = path.read_text(encoding="utf-8")
    if reuse.digest(text) != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return json.loads(text)


def templates(protocol, baseline):
    groups = [protocol[key] for key in ("demonstrations", "selection", "validation")] + [baseline["items"]]
    if [len(group) for group in groups] != [6, 10, 10, 8]:
        raise ValueError("Unexpected study split")
    names, uses = set(), set()
    for group in groups:
        group_names = {item["object"] for item in group}
        group_uses = {term for item in group for term in (item["use"], *item.get("related", []))}
        if len(group_names) != len(group) or names & group_names or uses & group_uses:
            raise ValueError("Overlapping objects or use keys across groups")
        names.update(group_names)
        uses.update(group_uses)
    forms = {}
    for candidate in protocol["candidates"]:
        examples = "".join(candidate["example"].format(**item) for item in protocol["demonstrations"])
        template = candidate["prefix"] + examples + candidate["query"]
        reuse.fixed_prompt(dict(baseline, receiver=template))
        for item in protocol["selection"] + protocol["validation"]:
            prompt = template.format(input=item["object"])
            words = " " + " ".join(reuse.words(prompt.replace("\n", " "), True)) + " "
            if any(f" {term} " in words for term in (item["use"], *item["related"])):
                raise ValueError("Written prompt contains its answer")
        forms[candidate["id"]] = template
    if len(forms) != 6 or forms.get("original") != baseline["receiver"]:
        raise ValueError("Missing a candidate or the EXP-011 reference")
    return forms


def leading_use(reply, item):
    words = reuse.words(reply["text"], reply["ended"])
    strict = bool(words) and words[0] == item["use"]
    accepted = strict or any(words[:len(phrase.split())] == phrase.split() for phrase in item["related"])
    return {"accepted": accepted, "strict": strict}


def score_set(items, replies):
    scores = [leading_use(reply, item) for item, reply in zip(items, replies, strict=True)]
    return {"trials": len(items), "accepted": sum(score["accepted"] for score in scores),
            "strict": sum(score["strict"] for score in scores)}


def choose(protocol, selection):
    names = [candidate["id"] for candidate in protocol["candidates"]]
    if set(selection) != set(names):
        raise ValueError("Incomplete selection run")
    return max(names, key=lambda name: (selection[name]["score"]["accepted"], selection[name]["score"]["strict"]))


def qualified(protocol, selected, validation):
    return (selected["accepted"] >= protocol["selection_min"]
            and validation["accepted"] >= protocol["validation_min"])


def written(engine, template, items, limit):
    replies = []
    for item in items:
        prompt = template.format(input=item["object"])
        reply, _ = reuse.generate(engine, engine.encode(prompt), limit)
        replies.append(reply)
    return {"replies": replies, "score": score_set(items, replies)}


def calibrate(engine, protocol, baseline, forms):
    limit = baseline["max_new_tokens"]
    selection = {name: written(engine, template, protocol["selection"], limit)
                 for name, template in forms.items()}
    winner = choose(protocol, selection)
    template = forms[winner]
    validation = written(engine, template, protocol["validation"], limit)
    ids, positions = reuse.receiver(engine, dict(baseline, receiver=template))
    return {
        "engine": engine.info(), "selection": selection, "winner": winner, "validation": validation,
        "qualified": qualified(protocol, selection[winner]["score"], validation["score"]),
        "template": template, "receiver_ids": ids, "positions": positions,
    }


def check_run(items, result, limit):
    for reply in result["replies"]:
        words = reuse.words(reply["text"], reply["ended"])
        count = len(reply["ids"])
        if (not 1 <= count <= limit or (not reply["ended"] and count != limit)
                or reply["first"] != (words[0] if words else None)):
            raise ValueError("Inconsistent written response")
    if score_set(items, result["replies"]) != result["score"]:
        raise ValueError("Inconsistent written score")


def check_freeze(record, protocol, baseline, forms, pins):
    meta = record["provenance"]
    if (meta["protocol"] != protocol or meta["checkpoints"] != pins or set(record["models"]) != set(pins)
            or meta["temperature"] != baseline["temperature"] or meta["max_new_tokens"] != baseline["max_new_tokens"]):
        raise ValueError("Calibration settings differ from the protocol")
    for slug, frozen in record["models"].items():
        if any(frozen["engine"][key] != pins[slug][key] for key in ("model", "revision", "fingerprint")):
            raise ValueError("Mismatched calibration checkpoint")
        for result in frozen["selection"].values():
            check_run(protocol["selection"], result, baseline["max_new_tokens"])
        check_run(protocol["validation"], frozen["validation"], baseline["max_new_tokens"])
        winner = choose(protocol, frozen["selection"])
        passed = qualified(protocol, frozen["selection"][winner]["score"], frozen["validation"]["score"])
        if frozen["winner"] != winner or frozen["template"] != forms[winner] or frozen["qualified"] != passed:
            raise ValueError("Calibration winner, prompt or qualification changed")


def compare_names(model, items):
    rows = model["trials"]
    labels = [row["text"]["label"] for row in rows[::2]]
    if labels != [row["text"]["label"] for row in rows[1::2]]:
        raise ValueError("Written-name responses differ within a clue pair")
    pairs = [(leading_use(row["text"]["label"], items[index // 2]),
              leading_use(row["responses"]["answer"]["real"], items[index // 2]))
             for index, row in enumerate(rows) if not row["literal"]]
    conditional = {}
    for metric in ("strict", "accepted"):
        solved = [real[metric] for label, real in pairs if label[metric]]
        conditional[metric] = {"hits": sum(solved), "trials": len(solved)}
    return {"distinct_names": score_set(items, labels), "conditional": conditional}


def verify_wires(archive, baseline, slug, previous):
    rows = reuse.source_rows(archive, baseline, slug)
    for row, old in zip(rows, previous["trials"], strict=True):
        if any(old[key] != value for key, value in row.items()):
            raise ValueError("EXP-011 wire, hash or trial identity differs from EXP-010")


def replay(engine, slug, frozen, baseline, archive, previous):
    if not frozen["qualified"]:
        raise ValueError("Written gate failed; packet replay forbidden")
    receiver = dict(baseline, receiver=frozen["template"])
    ids, positions = reuse.receiver(engine, receiver)
    if (engine.info() != frozen["engine"] or ids != frozen["receiver_ids"] or positions != frozen["positions"]):
        raise ValueError("Frozen checkpoint, prompt tokens or patch positions changed")
    verify_wires(archive, baseline, slug, previous)
    model = reuse.run_model(engine, slug, archive, receiver)
    model["summary"] = reuse.summarize(model, baseline["items"])
    model["written"] = compare_names(model, baseline["items"])
    before = previous["summary"]["answer"]["absent"]["channels"]
    after = model["summary"]["answer"]["absent"]["channels"]
    model["previous"] = before
    model["gain"] = after["real"]["strict"] - before["real"]["strict"]
    model["passed"] = model["summary"]["passed"] and model["gain"] > 0
    return model


def ratio(score, metric="accepted"):
    return f"{score[metric]}/{score['trials']}" if score["trials"] else "n/a"


def report(data):
    meta = data["provenance"]
    lines = ["# EXP-012: Written calibration and frozen packet replay", "", "## Measured", "",
             f"Joint prediction: **{'passed' if data['passed'] else 'failed'}**.", "",
             "Accepted means a leading use or fixed phrase. Strict means the exact first word.",
             "Only the selected prompt saw validation. A failed gate means no packet inference."]
    for slug, gate in data["gates"].items():
        winner = gate["winner"]
        validation = gate["validation"]
        lines.extend(["", f"## {slug}", "", f"Selected: `{winner}`. Written gate: "
                      f"**{'passed' if gate['qualified'] else 'failed'}**.", "",
                      "| Prompt | Selection | Strict | Validation | Strict |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for name, score in gate["selection"].items():
            held_out = f"{ratio(validation)} | {ratio(validation, 'strict')}" if name == winner else "- | -"
            lines.append(f"| {name} | {ratio(score)} | {ratio(score, 'strict')} | {held_out} |")
        lines.extend(["", "Frozen packet prompt:", "", "```text", gate["prompt"], "```"])
        if not gate["qualified"]:
            lines.extend(["", "**Not run:** written gate failed."])
            continue
        model = data["models"][slug]
        summary = model["summary"]
        primary = summary["answer"]["absent"]
        direct = model["written"]["distinct_names"]
        conditional = model["written"]["conditional"]
        lines.extend(["", f"Layer {model['layer']}/{model['engine']['layers']}. Transfer prediction: "
                      f"**{'passed' if model['passed'] else 'failed'}**. Primary strict gain: {model['gain']:+d} hits.", "",
                      f"Distinct written study names: {ratio(direct)} accepted, {ratio(direct, 'strict')} strict.",
                      f"Primary packet hits among written successes: {ratio(conditional['accepted'], 'hits')} accepted, "
                      f"{ratio(conditional['strict'], 'hits')} strict.",
                      f"Previously named correctly: {primary['prior_named']}/{primary['trials']}; "
                      f"strict switches to use: {primary['switches']}. Word-only fallbacks: {primary['word_fallbacks']}.", "",
                      "### Primary comparison", "", "Only clues without their canonical use word. Both columns are strict.", "",
                      "| Channel | EXP-011 | Frozen receiver |", "| --- | ---: | ---: |"])
        for channel in reuse.CHANNELS:
            before = model["previous"][channel]["strict"]
            after = primary["channels"][channel]["strict"]
            lines.append(f"| {channel} | {before}/{primary['trials']} | {after}/{primary['trials']} |")
        lines.extend(["", "### Recorded first words", "",
                      "A dash denotes no complete word on line one. Earlier is the diagnostic placeholder intervention.", "",
                      "| Row | Object | Use | Literal | Old name | Real | Blank | Random | Swapped | Word | Label | Clue | Earlier |",
                      "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for index, row in enumerate(model["trials"]):
            item = meta["items"][index // 2]
            replies = reuse.responses(model, index, "answer")
            cells = [str(row["source_row"]), item["object"], item["use"], "yes" if row["literal"] else "no",
                     row["prior_word"] or "-"]
            cells.extend(replies[name]["first"] or "-" for name in reuse.CHANNELS)
            cells.append(row["responses"]["description"]["real"]["first"] or "-")
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "### Real packets by site", "", "Best of eight is offline ranking, not generation.", "",
                      "| Site | Key | Strict | Mention | Named | Best of eight |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for site in reuse.POSITIONS:
            for group, scores in summary[site].items():
                counts = scores["channels"]["real"]
                values = [f"{counts[key]}/{scores['trials']}" for key in ("strict", "mention", "named", "restricted")]
                lines.append(f"| {site} | {group} | " + " | ".join(values) + " |")
    lines.extend(["", "## Provenance", "", "```json",
                  json.dumps({key: value for key, value in meta.items() if key not in ("protocol", "items")}, indent=2),
                  "```", "", "[Written runs](calibration.json), [protocol](protocol.json) and [replay evidence](results.json).", ""])
    return "\n".join(lines)


def execute(protocol, baseline, pins, offline, frozen=None):
    forms = templates(protocol, baseline)
    models = {}
    if frozen is not None:
        check_freeze(frozen, protocol, baseline, forms, pins)
        old = checked_json(BASELINE / "results.json", protocol["baseline_results_lf_sha256"])
        archive = reuse.load_archive(baseline["source"])
        if old["provenance"]["protocol"] != baseline or archive["provenance"]["checkpoints"] != pins:
            raise ValueError("Baseline configuration changed")
    for slug, pin in pins.items():
        if frozen is not None and not frozen["models"][slug]["qualified"]:
            print(f"{slug}: not run (failed written gate)", flush=True)
            continue
        engine = load_engine(pin["model"], pin["revision"], offline=offline)
        if any(engine.info()[key] != pin[key] for key in ("model", "revision", "fingerprint")):
            raise ValueError("Unexpected model identity")
        if frozen is None:
            model = calibrate(engine, protocol, baseline, forms)
            print(slug, "selection", {name: run["score"] for name, run in model["selection"].items()})
            print(slug, model["winner"], "validation", model["validation"]["score"], "qualified", model["qualified"])
        else:
            model = replay(engine, slug, frozen["models"][slug], baseline, archive, old["models"][slug])
            print(slug, "primary", model["summary"]["answer"]["absent"], "names", model["written"])
            print(slug, "compass A", json.dumps(model["trials"][8]["responses"]["answer"]["real"]["text"]))
        models[slug] = model
        del engine
    return models


def gate_summary(frozen, baseline):
    return {"winner": frozen["winner"], "qualified": frozen["qualified"],
            "prompt": frozen["template"].format(input=baseline["placeholder"]),
            "selection": {name: run["score"] for name, run in frozen["selection"].items()},
            "validation": frozen["validation"]["score"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "replay"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--calibration", type=Path, help="Frozen calibration.json (default: in output directory)")
    parser.add_argument("--sha256", help="Required for replay: SHA-256 printed by calibrate")
    args = parser.parse_args()
    replaying = args.phase == "replay"
    if replaying and not args.sha256:
        parser.error("Replay requires --sha256 for the frozen calibration record")
    if not replaying and (args.sha256 or args.calibration):
        parser.error("Calibration does not take replay inputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ("results.json", "results.md") if replaying else ("calibration.json",)
    if any((args.output_dir / name).exists() for name in names):
        parser.error("Choose a fresh output directory to preserve prior results")
    text = (HERE / "protocol.json").read_text(encoding="utf-8")
    protocol = json.loads(text)
    baseline = checked_json(BASELINE / "protocol.json", protocol["baseline_protocol_lf_sha256"])
    source = HERE.parent / baseline["source"]["experiment"]
    original = json.loads((source / "protocol.json").read_bytes())
    pins = original["models"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    frozen = None
    if replaying:
        frozen = checked_json(args.calibration or args.output_dir / "calibration.json", args.sha256)
    started = time.monotonic()
    models = execute(protocol, baseline, pins, args.offline, frozen)
    meta = {
        "protocol": protocol, "protocol_lf_sha256": reuse.digest(text),
        "protocol_commit": "8112b0ca2d7f0e5843786096e825c9f4301fd48c", "toolkit_commit": commit,
        "checkpoints": pins, "temperature": baseline["temperature"], "max_new_tokens": baseline["max_new_tokens"],
        "python": platform.python_version(), "numpy": version("numpy"), "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }
    data = {"provenance": meta, "models": models}
    if frozen is None:
        check_freeze(data, protocol, baseline, templates(protocol, baseline), pins)
    else:
        meta.update(calibration_lf_sha256=args.sha256, calibration_commit=frozen["provenance"]["toolkit_commit"],
                    source_sender=original["sender"], source_seed=original["seed"], items=baseline["items"])
        data["gates"] = {slug: gate_summary(entry, baseline) for slug, entry in frozen["models"].items()}
        data["passed"] = set(models) == set(pins) and all(model["passed"] for model in models.values())
    raw = json.dumps(data, allow_nan=False) + "\n"
    outputs = [raw, report(data)] if replaying else [raw]
    for name, content in zip(names, outputs, strict=True):
        with (args.output_dir / name).open("x", encoding="utf-8", newline="\n") as output:
            output.write(content)
    print(names[0], "LF SHA-256:", reuse.digest(raw), "seconds:", meta["seconds_including_loads"])


if __name__ == "__main__":
    main()
