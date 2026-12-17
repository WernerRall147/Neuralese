"""Exploratory distractor swap after noticing adjacent choices in EXP-007."""

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("calibration", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def matrix(rows, channel):
    counts = [[0] * 3 for _ in range(3)]
    for row in rows:
        counts[row["target"]][study.choice(row, channel)] += 1
    return counts


def swap_order(cards, slot):
    order = cards[:]
    first, second = [index for index in range(3) if index != slot]
    order[first], order[second] = order[second], order[first]
    return order


def swap_scores(original, reversed_rows, channel):
    partners = {(tuple(row["cards"]), row["target"]): row for row in reversed_rows}
    if len(partners) != len(reversed_rows) or len(partners) != len(original):
        raise ValueError("Swap trials must be unique and balanced")
    counts = [{"pairs": 0, "both_target": 0, "both_next": 0, "changed_word": 0} for _ in range(3)]
    for row in original:
        slot = row["target"]
        order = swap_order(row["cards"], slot)
        partner = partners.pop((tuple(order), slot), None)
        if partner is None:
            raise ValueError("Missing matched distractor swap")
        before, after = study.choice(row, channel), study.choice(partner, channel)
        outcome = counts[slot]
        outcome["pairs"] += 1
        outcome["both_target"] += before == after == slot
        outcome["both_next"] += before == after == slot + 1
        outcome["changed_word"] += row["cards"][before] != order[after]
    counts[2]["both_next"] = None
    return counts


def original_swaps(engine, previous):
    """Use an uncached full prompt to cross-check the original English errors."""
    source = previous["provenance"]["protocol"]
    tokens = {word: study.behaviour.single_token(engine, word) for word in source["labels"]}
    rows = []
    for row in previous["trials"]:
        slot = row["target"]
        order = swap_order(row["cards"], slot)
        prompt = source["listener"].format(cards=", ".join(order)).format(order[slot])
        logits = engine.forward(engine.encode(prompt)).logits.astype(study.np.float64)
        english = study.choices(study.log_softmax(logits)[[tokens[word] for word in order]])
        rows.append({"trace_id": row["trace_id"], "cards": order, "target": slot, "channels": {"text": english}})
    return {"trials": rows, "scores": swap_scores(previous["trials"], rows, "text"),
            "swapped_matrix": matrix(rows, "text")}


def full_vocabulary(engine, template, tokens, original):
    """Check whether the forced-choice answer also wins against every other token."""
    trials = []
    for row in original:
        cards, slot = row["cards"], row["target"]
        prompt = template.format(cards=", ".join(cards)).format(cards[slot])
        logits = engine.forward(engine.encode(prompt)).logits
        ids = [tokens[word] for word in cards]
        top = int(logits.argmax())
        trials.append({"cards": cards, "target": slot, "target_id": ids[slot], "top_id": top,
                       "top_token": engine.token_text(top), "restricted": int(logits[ids].argmax())})
    return {
        "trials": trials,
        "scores": {"trials": len(trials),
                   "correct": sum(row["target_id"] == row["top_id"] for row in trials),
                   "restricted_correct": sum(row["target"] == row["restricted"] for row in trials),
                   "different_from_cached": sum(row["restricted"] != study.choice(source, "text")
                                                for row, source in zip(trials, original, strict=True))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.results.read_bytes())
    previous = json.loads((study.BASE / "results.json").read_bytes())
    protocol = source["provenance"]["protocol"]
    labels = protocol["validation"]
    selected = source["summary"]["selected"]
    placeholder = source["provenance"]["sender_protocol"]["placeholder"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=study.ROOT, text=True).strip()
    provenance = {"toolkit_commit": commit, "python": platform.python_version(), "numpy": study.np.__version__,
                  "platform": platform.platform(), "cpu": platform.processor(), "protocol": protocol,
                  "selected": selected, "placeholder": placeholder,
                  "study_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest()}
    result = {"provenance": provenance, "exp007_english": matrix(previous["trials"], "text"), "models": {}}
    started = time.monotonic()
    for slug, pin in protocol["models"].items():
        engine = study.load_pinned(pin, labels + [placeholder], args.offline)
        if engine.fingerprint == previous["provenance"]["engine"]["fingerprint"]:
            result["exp007_swaps"] = original_swaps(engine, previous)
            print("Original English after swapping distractors:", result["exp007_swaps"]["scores"], flush=True)
        tokens = {word: study.behaviour.single_token(engine, word) for word in labels}
        result["models"][slug] = {}
        for name in ("original", selected):
            original = source["validation"][slug][name]
            unrestricted = full_vocabulary(engine, protocol["listeners"][name], tokens, original)
            print(slug, name, "Full vocabulary:", unrestricted["scores"], flush=True)
            schedule = [(cards[::-1], targets) for cards, targets in study.rotations(labels)]
            rows = study.measure(engine, protocol["listeners"][name], placeholder, tokens, schedule)
            scores = {channel: swap_scores(original, rows, channel) for channel in ("text", "blank")}
            result["models"][slug][name] = {"reversed": rows, "scores": scores, "full_vocabulary": unrestricted}
            print(slug, name, scores, flush=True)
        del engine
    provenance["seconds_including_loads"] = round(time.monotonic() - started, 3)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "order.json").write_text(json.dumps(result, allow_nan=False) + "\n",
                                                encoding="utf-8", newline="\n")
    print("EXP-007 English, target rows vs chosen columns:", result["exp007_english"])


if __name__ == "__main__":
    main()