"""EXP-007: a fixed three-card communication and English substitution benchmark."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import random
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

from neuralese.lab import behaviour, dictionary, packet
from neuralese.lab.engine import log_softmax

VECTORS = ("expected", "residual", "random")
READERS = ("nearest", "lens", "dictionary")


def send(engine, protocol, tokens):
    """The sender sees a label but no listener scene. Only the message crosses roles."""
    prefix = engine.encode(protocol["speaker_prefix"])
    suffix = engine.tokenizer.encode(protocol["speaker_suffix"], special=False)
    layer = protocol["layer"]
    ids = list(tokens.values())
    messages = {}
    for index, (word, token) in enumerate(tokens.items()):
        output = engine.forward([*prefix, token, *suffix], collect=True)
        residual = output.states[layer, len(prefix)]
        probabilities = np.exp(log_softmax(output.logits[ids].astype(np.float64)))
        expected = probabilities @ engine.embed[ids]
        control = behaviour.random_vectors(residual, 1, protocol["seed"] + index)[0]
        messages[word] = {"text": word, "blank": ""}
        for channel, vector, depth in (("expected", expected, 0), ("residual", residual, layer),
                                       ("random", control, layer)):
            packed = packet.pack([vector], model=engine.name, fingerprint=engine.fingerprint,
                                 layer=depth, dtype=protocol["dtype"])
            messages[word][channel] = packet.to_compact(packed)
    return messages


def observe(engine, vector, ids, references):
    """The readers see the packet vector and candidates, not the target or listener output."""
    direction = vector / np.linalg.norm(vector)
    return {
        "nearest": int(np.argmax(engine.unit_embeddings()[ids] @ direction)),
        "lens": int(np.argmax(engine.unembed(vector[None])[0, ids])),
        "dictionary": int(np.argmax(references @ direction)),
    }


def play(engine, protocol, document):
    identity = {"model": engine.name, "revision": engine.revision, "fingerprint": engine.fingerprint}
    if document["model"] != identity or any(protocol[key] != value for key, value in identity.items()):
        raise ValueError("Model, dictionary and protocol must use the same pinned weights")
    labels = protocol["labels"]
    tokens = {word: behaviour.single_token(engine, word) for word in labels}
    if len(set(tokens.values())) != len(labels) or len(labels) < 3:
        raise ValueError("Use at least three distinct single-token labels")
    references = {}
    for depth in (0, protocol["layer"]):
        entries = {entry["word"]: dictionary.vector(entry) for entry in
                   dictionary.find(document, layer=depth, status="validated")}
        if not entries.keys() >= tokens.keys():
            raise ValueError(f"Incomplete reference dictionary at layer {depth}")
        references[depth] = {}
        for word in labels:
            row = np.asarray(entries[word], dtype=np.float64)
            if row.shape != (engine.d_model,) or not np.any(row):
                raise ValueError(f"Invalid reference for {word} at layer {depth}")
            references[depth][word] = row / np.linalg.norm(row)

    messages = send(engine, protocol, tokens)
    schedule = random.Random(protocol["seed"])
    trials = []
    for triple in itertools.combinations(labels, 3):
        cards = list(triple)
        schedule.shuffle(cards)
        ids = [tokens[word] for word in cards]
        template = protocol["listener"].format(cards=", ".join(cards))
        listener = behaviour.Templates(engine, [template], protocol["placeholder"])
        written = np.stack([log_softmax(listener.written(token)[0, ids]) for token in ids])
        blank = log_softmax(listener.baseline()[0, ids])
        for target in schedule.sample(range(3), 3):
            channels = {"text": {"p": np.exp(written[target]).tolist()},
                        "blank": {"p": np.exp(blank).tolist()}}
            for channel in VECTORS:
                received = packet.load(messages[cards[target]][channel])
                depth = received["layer"]
                vector = np.asarray(received["vectors"][0], dtype=np.float32)
                candidates = np.stack([references[depth][word] for word in cards])
                reads = observe(engine, vector, ids, candidates)
                beliefs = log_softmax(listener.injected(vector, depth)[0, ids])
                channels[channel] = {
                    "p": np.exp(beliefs).tolist(), "reads": reads,
                    "kl_bits": np.maximum(0, behaviour.kl_bits(beliefs, written)).tolist(),
                }
            trials.append({"trace_id": f"exp007-{len(trials) + 1:04d}", "cards": cards,
                           "target": target, "channels": channels})
    return {"messages": messages, "trials": trials}


def summarize(result):
    trials = result["trials"]
    scores = {}
    for name in ("text", *VECTORS, "blank"):
        rows = [trial["channels"][name] for trial in trials]
        targets = [trial["target"] for trial in trials]
        successes = [int(np.argmax(row["p"])) == target for row, target in zip(rows, targets)]
        sizes = [len(result["messages"][trial["cards"][trial["target"]]][name].encode())
                 for trial in trials]
        score = {"correct": sum(successes), "mean_bytes": fmean(sizes)}
        scores[name] = score
        if name not in VECTORS:
            continue
        score["oracle_kl"] = fmean(row["kl_bits"][target] for row, target in zip(rows, targets))
        score["uniform_kl"] = fmean(fmean(row["kl_bits"]) for row in rows)
        score["readers"] = {}
        for reader in READERS:
            choices = [row["reads"][reader] for row in rows]
            hits = [choice == target for choice, target in zip(choices, targets)]
            score["readers"][reader] = {
                "correct": sum(hits),
                "listener_only": sum(success and not hit for success, hit in zip(successes, hits)),
                "kl_bits": fmean(row["kl_bits"][choice] for row, choice in zip(rows, choices)),
            }
    return {"scenes": len({tuple(trial["cards"]) for trial in trials}),
            "trials": len(trials), "channels": scores}


def report(result):
    summary = result["summary"]
    count = summary["trials"]
    lines = ["# EXP-007: Hidden-card results", "", "## Measured", "",
             f"{summary['scenes']} scenes; {count} trials per channel. Chance: {count // 3}/{count}.", "",
             "| Channel | Listener correct | Mean message bytes |", "| --- | ---: | ---: |"]
    for name, score in summary["channels"].items():
        lines.append(f"| {name} | {score['correct']}/{count} | {score['mean_bytes']:.2f} |")
    lines.extend(["", "KL(packet || English) in bits. Lower is closer. Listener only counts trials",
                  "where the listener chose the target but the reader did not.", "",
                  "| Channel | Reader | Correct | Listener only | Mean KL | Oracle KL | Uniform KL | Beats uniform |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"])
    for name in VECTORS:
        channel = summary["channels"][name]
        for reader, score in channel["readers"].items():
            beats = "yes" if score["kl_bits"] < channel["uniform_kl"] else "no"
            lines.append(f"| {name} | {reader} | {score['correct']}/{count} | {score['listener_only']} | "
                         f"{score['kl_bits']:.6f} | {channel['oracle_kl']:.6f} | "
                         f"{channel['uniform_kl']:.6f} | {beats} |")
    lines.extend(["", "## Provenance", "", "```json", json.dumps(result["provenance"], indent=2),
                  "```", "", "[All trials and wire messages](results.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the cached checkpoint only")
    parser.add_argument("--output-dir", type=Path, help="Write results.json and results.md here")
    args = parser.parse_args()
    protocol_path = HERE / "protocol.json"
    dictionary_path = ROOT / "dictionary" / "smollm2-135m.json"
    protocol = json.loads(protocol_path.read_bytes())
    document = dictionary.load(dictionary_path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    engine = load_engine(protocol["model"], protocol["revision"], offline=args.offline)
    started = time.perf_counter()
    result = play(engine, protocol, document)
    result["summary"] = summarize(result)
    result["provenance"] = {
        "toolkit_commit": commit, "engine": engine.info(), "protocol": protocol,
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "dictionary_sha256": hashlib.sha256(dictionary_path.read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "tokenizers": version("tokenizers"),
        "platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "seconds_excluding_load": round(time.perf_counter() - started, 3),
    }
    markdown = report(result)
    if args.output_dir:
        args.output_dir.mkdir(exist_ok=True, parents=True)
        raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
        (args.output_dir / "results.json").write_text(raw, encoding="utf-8", newline="\n")
        (args.output_dir / "results.md").write_text(markdown, encoding="utf-8", newline="\n")
    sys.stdout.write(markdown)


if __name__ == "__main__":
    main()
