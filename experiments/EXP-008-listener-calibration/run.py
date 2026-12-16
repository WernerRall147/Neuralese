"""EXP-008: calibrate a shared listener on English, then replay EXP-007."""

import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "EXP-007-hidden-card"
sys.path.insert(0, str(ROOT))

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()

import numpy as np

from neuralese.lab import behaviour, packet
from neuralese.lab.engine import log_softmax

spec = importlib.util.spec_from_file_location("hidden_card", BASE / "run.py")
game = importlib.util.module_from_spec(spec)
spec.loader.exec_module(game)


def check_splits(protocol, original):
    groups = [protocol["calibration"], protocol["validation"], original["labels"]]
    words = [word for group in groups for word in group]
    if len(set(words)) != len(words) or min(map(len, groups)) < 3:
        raise ValueError("Calibration, validation and replay require distinct labels")
    if protocol["listeners"]["original"] != original["listener"]:
        raise ValueError("The baseline must use the original EXP-007 listener")


def rotations(labels):
    for triple in itertools.combinations(labels, 3):
        for offset in range(3):
            yield list(triple[offset:] + triple[:offset]), range(3)


def choices(logprobs):
    return {"p": np.exp(log_softmax(logprobs)).tolist(), "mass": float(np.exp(logprobs).sum())}


def measure(engine, template, placeholder, tokens, schedule, *, messages=None, references=None):
    trials = []
    for cards, targets in schedule:
        ids = [tokens[word] for word in cards]
        prompt = template.format(cards=", ".join(cards))
        listener = behaviour.Templates(engine, [prompt], placeholder)
        written = np.stack([listener.written(token)[0, ids] for token in ids])
        blank = choices(listener.baseline()[0, ids])
        for target in targets:
            channels = {"text": choices(written[target]), "blank": blank}
            if messages is not None:
                for channel in game.VECTORS:
                    received = packet.load(messages[cards[target]][channel])
                    depth = received["layer"]
                    if (received["model"] != engine.name or received["fingerprint"] != engine.fingerprint
                            or received["count"] != 1 or received["dim"] != engine.d_model):
                        raise ValueError("Message and listener must use the same weights and dimensions")
                    vector = np.asarray(received["vectors"][0], dtype=np.float32)
                    candidates = np.stack([references[depth][word] for word in cards])
                    reads = game.observe(engine, vector, ids, candidates)
                    logprobs = listener.injected(vector, depth)[0, ids]
                    distances = behaviour.kl_bits(log_softmax(logprobs), log_softmax(written))
                    channels[channel] = {**choices(logprobs), "reads": reads,
                                         "kl_bits": np.maximum(0, distances).tolist()}
            trials.append({"cards": cards, "target": target, "channels": channels})
    return trials


def choice(row, name):
    probabilities = row["channels"][name]["p"]
    return probabilities.index(max(probabilities))


def diagnose(rows, name="text"):
    hits, counts, selected = [0] * 3, [0] * 3, [0] * 3
    outcomes = defaultdict(set)
    target_probs = []
    below_blank = 0
    for row in rows:
        cards, target = row["cards"], row["target"]
        answer = choice(row, name)
        counts[target] += 1
        hits[target] += answer == target
        selected[answer] += 1
        outcomes[tuple(sorted(cards)), cards[target]].add(cards[answer])
        probability = row["channels"][name]["p"][target]
        target_probs.append(probability)
        below_blank += probability < row["channels"]["blank"]["p"][target]
    return {
        "trials": len(rows), "correct": sum(hits), "by_position": hits,
        "position_trials": counts, "chosen_positions": selected,
        "mean_p_target": fmean(target_probs), "below_blank": below_blank,
        "mean_card_mass": fmean(row["channels"][name]["mass"] for row in rows),
        "order_changes": (sum(len(values) > 1 for values in outcomes.values())
                  if len(rows) > len(outcomes) else None),
        "scene_targets": len(outcomes),
    }


def select_listener(protocol, calibration):
    """Only the calibration split may be supplied here. Ties retain protocol order."""
    def rank(name):
        accuracies = [scores[name]["correct"] / scores[name]["trials"] for scores in calibration.values()]
        return min(accuracies), sum(accuracies)

    return max(protocol["candidates"], key=rank)


def passes_gate(protocol, score):
    return (score["correct"] / score["trials"] >= protocol["minimum_accuracy"]
            and all(hits / total >= protocol["minimum_per_position"]
                    for hits, total in zip(score["by_position"], score["position_trials"])))


def english_trials(engine, protocol, original, split):
    tokens = {word: behaviour.single_token(engine, word) for word in protocol[split]}
    return {name: measure(engine, template, original["placeholder"], tokens, rotations(protocol[split]))
            for name, template in protocol["listeners"].items()}


def prototypes(engine, tokens, original, contexts):
    """Same construction as EXP-006, without assigning any dictionary evidence status."""
    references = {0: {}, original["layer"]: {}}
    for word, token in tokens.items():
        states = behaviour.context_states(engine, token, contexts)
        for depth, layer in references.items():
            stored = packet.pack([states[depth]], model=engine.name, fingerprint=engine.fingerprint,
                                 layer=depth, dtype=original["dtype"])
            values = np.asarray(stored["vectors"][0], dtype=np.float64)
            layer[word] = values / np.linalg.norm(values)
    return references


def replay(engine, protocol, original, schedule, selected):
    """Generate each message once, then change only the listener template."""
    tokens = {word: behaviour.single_token(engine, word) for word in original["labels"]}
    messages = game.send(engine, original, tokens)
    references = prototypes(engine, tokens, original, protocol["reference_contexts"])
    scenes = []
    for start in range(0, len(schedule), 3):
        group = schedule[start:start + 3]
        if (any(row["cards"] != group[0]["cards"] for row in group)
                or sorted(row["target"] for row in group) != [0, 1, 2]):
            raise ValueError("Expected a complete group of three EXP-007 targets")
        scenes.append((group[0]["cards"], [row["target"] for row in group]))
    listeners = {}
    for name in ("original", selected):
        trials = measure(engine, protocol["listeners"][name], original["placeholder"], tokens, scenes,
                         messages=messages, references=references)
        for trial, source in zip(trials, schedule, strict=True):
            trial["trace_id"] = source["trace_id"]
        listeners[name] = trials
    return {"messages": messages, "listeners": listeners}


def paired_changes(before, after, channel):
    gained = lost = 0
    for left, right in zip(before, after, strict=True):
        if any(left[key] != right[key] for key in ("trace_id", "cards", "target")):
            raise ValueError("Cannot pair different hidden-card trials")
        old_hit = choice(left, channel) == left["target"]
        new_hit = choice(right, channel) == right["target"]
        gained += new_hit and not old_hit
        lost += old_hit and not new_hit
    return {"gained": gained, "lost": lost}


def replay_summary(data, selected):
    listeners = data["listeners"]
    reports = {}
    for name, trials in listeners.items():
        scores = game.summarize({"trials": trials, "messages": data["messages"]})
        for channel, metrics in scores["channels"].items():
            metrics.update(diagnose(trials, channel))
        reports[name] = scores
    paired = {name: paired_changes(listeners["original"], listeners[selected], name)
              for name in reports[selected]["channels"]}
    return {"listeners": reports, "paired": paired}


def english_scores(models):
    return {slug: {name: diagnose(rows) for name, rows in prompts.items()}
            for slug, prompts in models.items()}


def summarize(data):
    protocol = data["provenance"]["protocol"]
    calibration = english_scores(data["calibration"])
    selected = select_listener(protocol, calibration)
    validation = english_scores(data["validation"])
    gates = {slug: {"calibration": passes_gate(protocol, calibration[slug][selected]),
                    "validation": passes_gate(protocol, validation[slug][selected])}
             for slug in protocol["models"]}
    return {
        "selected": selected, "gates": gates, "passed": all(all(checks.values()) for checks in gates.values()),
        "calibration": calibration, "validation": validation,
        "replay": {slug: replay_summary(results, selected) for slug, results in data["replay"].items()},
    }


def load_pinned(pin, words, offline):
    engine = load_engine(pin["model"], pin["revision"], offline=offline)
    info = engine.info()
    if any(info[key] != value for key, value in pin.items()):
        raise ValueError("Loaded checkpoint does not match the pinned model, revision and fingerprint")
    if len({behaviour.single_token(engine, word) for word in words}) != len(words):
        raise ValueError("Task labels and placeholder must have distinct token IDs")
    return engine


def run(protocol, original, schedule, offline):
    check_splits(protocol, original)
    words = protocol["calibration"] + protocol["validation"] + original["labels"] + [original["placeholder"]]
    data = {"calibration": {}, "validation": {}, "replay": {}}
    engines = {}
    started = time.monotonic()
    for slug, pin in protocol["models"].items():
        print(f"Calibration: {slug}", file=sys.stderr, flush=True)
        engine = load_pinned(pin, words, offline)
        engines[slug] = engine.info()
        data["calibration"][slug] = english_trials(engine, protocol, original, "calibration")
        del engine
    selected = select_listener(protocol, english_scores(data["calibration"]))
    print(f"Locked listener: {selected}", file=sys.stderr, flush=True)
    for slug, pin in protocol["models"].items():
        print(f"Validation: {slug}", file=sys.stderr, flush=True)
        engine = load_pinned(pin, words, offline)
        data["validation"][slug] = english_trials(engine, protocol, original, "validation")
        print(f"Paired replay: {slug}", file=sys.stderr, flush=True)
        data["replay"][slug] = replay(engine, protocol, original, schedule, selected)
        del engine
    data["provenance"] = {
        "protocol": protocol, "sender_protocol": original, "engines": engines,
        "python": platform.python_version(), "numpy": np.__version__, "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_including_loads": round(time.monotonic() - started, 3),
    }
    data["summary"] = summarize(data)
    return data


def positions(metrics):
    return ", ".join(f"{hits}/{total}" for hits, total in zip(metrics["by_position"], metrics["position_trials"]))


def report(data):
    summary = data["summary"]
    selected = summary["selected"]
    status = "passed" if summary["passed"] else "failed; exploratory replay only"
    lines = ["# EXP-008: Listener calibration", "", "## Measured", "",
             f"Selected `{selected}`. Joint calibration and validation gates: **{status}**.", "",
             "P(target) is conditional on the three labels. Mass is their total unrestricted probability.",
             "Switches count scene-target pairs whose chosen word changed under cyclic rotation."]
    for split in ("calibration", "validation"):
        lines.extend(["", f"## {split.title()}", "",
                      "| Model | Prompt | Hits | Hits by position | P(target) | Mass | Below blank | Switches | Gate |",
                      "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"])
        for slug, prompts in summary[split].items():
            for name, metrics in prompts.items():
                gate = "pass" if summary["gates"][slug][split] else "fail"
                lines.append(f"| {slug} | {name} | {metrics['correct']}/{metrics['trials']} | {positions(metrics)} "
                             f"| {metrics['mean_p_target']:.5f} | {metrics['mean_card_mass']:.5f} "
                             f"| {metrics['below_blank']} | {metrics['order_changes']}/{metrics['scene_targets']} "
                             f"| {gate if name == selected else ''} |")
    for slug, replayed in summary["replay"].items():
        old = replayed["listeners"]["original"]
        new = replayed["listeners"][selected]
        count = new["trials"]
        lines.extend(["", f"## {slug}: paired replay", "",
                      "| Channel | Original | Selected | Gained | Lost | Original by position | Selected by position |",
                      "| --- | ---: | ---: | ---: | ---: | --- | --- |"])
        for channel, change in replayed["paired"].items():
            before = old["channels"][channel]
            after = new["channels"][channel]
            lines.append(f"| {channel} | {before['correct']}/{count} | {after['correct']}/{count} "
                         f"| {change['gained']} | {change['lost']} | {positions(before)} | {positions(after)} |")
        lines.extend(["", "KL(packet || English) in bits. Prototype means a fresh same-checkpoint context mean.", "",
                      "| Prompt | Channel | Reader | Hits | Listener only | Mean KL | Oracle KL | Uniform KL |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for prompt, results in replayed["listeners"].items():
            for channel in game.VECTORS:
                scores = results["channels"][channel]
                for reader, values in scores["readers"].items():
                    label = "prototype" if reader == "dictionary" else reader
                    lines.append(f"| {prompt} | {channel} | {label} | {values['correct']}/{count} "
                                 f"| {values['listener_only']} | {values['kl_bits']:.6f} "
                                 f"| {scores['oracle_kl']:.6f} | {scores['uniform_kl']:.6f} |")
    lines.extend(["", "## Provenance", "", "```json", json.dumps(data["provenance"], indent=2),
                  "```", "", "[Raw trials, messages and scores](results.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached weights only")
    parser.add_argument("--output-dir", type=Path, help="Write results.json and results.md here")
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    source = json.loads((BASE / "results.json").read_bytes())
    schedule = [{key: row[key] for key in ("trace_id", "cards", "target")} for row in source["trials"]]
    data = run(protocol, source["provenance"]["protocol"], schedule, args.offline)
    data["provenance"].update(toolkit_commit=commit, original_commit=source["provenance"]["toolkit_commit"],
                              schedule_sha256=hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest())
    markdown = report(data)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "results.json").write_text(json.dumps(data, allow_nan=False) + "\n",
                                                      encoding="utf-8", newline="\n")
        (args.output_dir / "results.md").write_text(markdown, encoding="utf-8", newline="\n")
    sys.stdout.write(markdown)


if __name__ == "__main__":
    main()
