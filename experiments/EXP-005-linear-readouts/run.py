"""EXP-005: linear readouts through the illegible band.

Fits one closed-form ridge regression per layer and target on book text, then compares
it with the training-free readouts of EXP-001 on held-out text:

* linear shortcut: h_l -> h_final, read through the final norm and unembedding
  (Din et al.), against the logit lens, which is the identity map;
* identity probe: h_l -> input embedding of the current token, decoded by cosine nearest
  neighbour, against the raw nearest embedding;
* previous-token probe: h_l -> input embedding of the previous token;
* control probe: h_l -> input embedding of a randomly permuted current token. A probe can
  only fit it by memorizing token types (Hewitt and Liang's control task).

    pip install -e ".[local]"
    python experiments/EXP-005-linear-readouts/run.py > experiments/EXP-005-linear-readouts/results.md

Downloads two public-domain books from Project Gutenberg once (0.8 MB) and caches them
next to the model weights.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()  # Must run before numpy loads its BLAS.

import numpy as np  # noqa: E402

from neuralese.lab import communicate  # noqa: E402
from neuralese.lab.engine import log_softmax  # noqa: E402
from neuralese.lab.weights import cache_root  # noqa: E402

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BOOKS = {
    "alice": ("Alice's Adventures in Wonderland", 11),
    "sherlock": ("The Adventures of Sherlock Holmes", 1661),
}
SENTENCES = [  # The six identity sentences of EXP-001.
    "The cat sat on the mat near the window.",
    "Scientists discovered a new species of frog in the rainforest.",
    "She played the violin at the concert last night.",
    "The river flows quickly through the narrow valley.",
    "My grandmother baked bread every Sunday morning.",
    "Engineers built a bridge across the wide canyon.",
]
CHUNK = 128
TEST_FRACTION = 0.2
VALIDATION_EVERY = 10  # every 10th training chunk chooses the ridge strength
OOD_SKIP = 10  # Sherlock chunks skipped, past the table of contents
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # times the mean input variance
TARGETS = ("final", "current", "previous", "control")
SEED = 0
LN2 = math.log(2)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def book(key):
    """Download (once) and clean a Project Gutenberg text; return provenance and body."""
    title, number = BOOKS[key]
    url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
    path = cache_root() / "corpora" / f"pg{number}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "neuralese-lab"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    start = re.search(r"\*\*\* START OF TH[EI]S? PROJECT GUTENBERG EBOOK[^\n]*\n", text)
    end = re.search(r"\*\*\* END OF TH[EI]S? PROJECT GUTENBERG EBOOK", text)
    if not start or not end:
        raise SystemExit(f"{path} has no Project Gutenberg start and end markers")
    paragraphs = (" ".join(line.strip() for line in block.splitlines() if line.strip())
                  for block in re.split(r"\n\s*\n", text[start.end():end.start()]))
    body = "\n\n".join(p for p in paragraphs if p)
    return {
        "title": title, "url": url, "sha256": hashlib.sha256(raw).hexdigest(),
        "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(), "characters": len(body),
    }, body


def split_chunks(engine, text):
    ids = engine.tokenizer.encode(text, special=False)
    return len(ids), [ids[i:i + CHUNK] for i in range(0, len(ids) - CHUNK + 1, CHUNK)]


def rms(x):
    """Scale each vector to unit root-mean-square; every readout here ignores scale."""
    return x / np.sqrt(np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True) + 1e-12)


def states_and_targets(engine, chunk, unit, perm):
    """Residual states and regression targets; position 0 (the attention sink) is dropped."""
    ids = np.asarray(chunk)
    states = engine.forward(ids, collect=True, logits=None).states
    targets = {
        "final": rms(states[-1][1:]),
        "current": unit[ids[1:]],
        "previous": unit[ids[:-1]],
        "control": unit[perm[ids[1:]]],
    }
    return ids, states, targets


class Gram:
    """Running sums for affine least squares of several targets on one input."""

    def __init__(self, d):
        self.n = 0
        self.sx, self.sxx = np.zeros(d), np.zeros((d, d))
        self.sy = {t: np.zeros(d) for t in TARGETS}
        self.sxy = {t: np.zeros((d, d)) for t in TARGETS}

    def add(self, x, ys):
        x = x.astype(np.float64)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += x.T @ x
        for target, y in ys.items():
            y = y.astype(np.float64)
            self.sy[target] += y.sum(0)
            self.sxy[target] += x.T @ y

    def solvers(self):
        """Return {target: strength -> (W, b)}: ridge on centred data, sharing one eigh."""
        mx = self.sx / self.n
        values, vectors = np.linalg.eigh(self.sxx / self.n - np.outer(mx, mx))
        scale = values.sum() / len(values)

        def solver(target):
            my = self.sy[target] / self.n
            projected = vectors.T @ (self.sxy[target] / self.n - np.outer(mx, my))

            def solve(strength):
                w = vectors @ (projected / (values + strength * scale)[:, None])
                return w, my - mx @ w
            return solve
        return {target: solver(target) for target in TARGETS}


def fit_maps(engine, fit, val, layers, unit, perm):
    grams = {layer: Gram(engine.d_model) for layer in layers}
    for index, chunk in enumerate(fit):
        _, states, targets = states_and_targets(engine, chunk, unit, perm)
        for layer in layers:
            grams[layer].add(rms(states[layer][1:]), targets)
        if index % 50 == 49:
            log(f"accumulated {index + 1}/{len(fit)} training chunks")
    val_x = {layer: [] for layer in layers}
    val_y = {target: [] for target in TARGETS}
    for chunk in val:
        _, states, targets = states_and_targets(engine, chunk, unit, perm)
        for layer in layers:
            val_x[layer].append(rms(states[layer][1:]))
        for target in TARGETS:
            val_y[target].append(targets[target])
    val_y = {t: np.concatenate(v).astype(np.float64) for t, v in val_y.items()}
    maps, chosen = {}, {}
    for layer in layers:
        x_val = np.concatenate(val_x[layer]).astype(np.float64)
        chosen[layer] = {}
        solvers = grams[layer].solvers()
        for target in TARGETS:
            errors = []
            for strength in LAMBDAS:
                w, b = solvers[target](strength)
                errors.append(float(np.mean(np.sum((x_val @ w + b - val_y[target]) ** 2, -1))))
            chosen[layer][target] = LAMBDAS[int(np.argmin(errors))]
        grams[layer].add(x_val, val_y)  # Refit on all training chunks with the chosen strengths.
        solvers = grams[layer].solvers()
        maps[layer] = {}
        for target in TARGETS:
            w, b = solvers[target](chosen[layer][target])
            maps[layer][target] = (w.astype(np.float32), b.astype(np.float32))
        grams[layer] = val_x[layer] = None
    return maps, chosen


def nearest(vectors, unit):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.argmax((vectors / np.maximum(norms, 1e-12)) @ unit.T, axis=-1)


def evaluate(engine, chunks, layers, maps, unit, perm, seen, label):
    word_cache = {}

    def is_word(token):
        if token not in word_cache:
            word_cache[token] = engine.token_text(token).strip().isalpha()
        return word_cache[token]

    sums = {layer: {} for layer in layers}
    counts = {"positions": 0, "next_positions": 0, "word_positions": 0, "unseen_positions": 0}

    def add(layer, key, value):
        sums[layer][key] = sums[layer].get(key, 0.0) + float(value)

    for index, chunk in enumerate(chunks):
        ids, states, _ = states_and_targets(engine, chunk, unit, perm)
        final = log_softmax(engine.unembed(states[-1][1:]))
        p_final, final_top = np.exp(final), final.argmax(-1)
        current, previous, successor = ids[1:], ids[:-1], ids[2:]
        words = np.array([is_word(t) for t in current.tolist()])
        unseen = ~seen[current]
        counts["positions"] += len(current)
        counts["next_positions"] += len(successor)
        counts["word_positions"] += int(words.sum())
        counts["unseen_positions"] += int(unseen.sum())
        for layer in layers:
            raw, (w, b) = states[layer][1:], maps[layer]["final"]
            x = rms(raw)
            for name, logits in (("lens", engine.unembed(raw)), ("shortcut", engine.unembed(x @ w + b))):
                logprobs = log_softmax(logits)
                top = logprobs.argmax(-1)
                add(layer, f"{name}_agrees", (top == final_top).sum())
                add(layer, f"{name}_kl_bits", (p_final * (final - logprobs)).sum(dtype=np.float64) / LN2)
                add(layer, f"{name}_next", (top[:-1] == successor).sum())
            hit = nearest(raw, unit) == current
            add(layer, "nearest", hit.sum())
            add(layer, "nearest_words", hit[words].sum())
            for target, truth in (("current", current), ("previous", previous),
                                  ("control", perm[current])):
                w, b = maps[layer][target]
                hit = nearest(x @ w + b, unit) == truth
                add(layer, target, hit.sum())
                if target != "previous":
                    add(layer, f"{target}_unseen", hit[unseen].sum())
                if target == "current":
                    add(layer, "current_words", hit[words].sum())
        if index % 20 == 19:
            log(f"{label}: evaluated {index + 1}/{len(chunks)} chunks")
    denominators = {"next": "next_positions", "words": "word_positions", "unseen": "unseen_positions"}
    rows = []
    for layer in layers:
        row = {"layer": layer}
        for key, total in sums[layer].items():
            suffix = key.rsplit("_", 1)[-1]
            row[key] = total / max(1, counts[denominators.get(suffix, "positions")])
        rows.append(row)
    return {"counts": counts, "layers": rows}


def first_layer(rows, key, threshold):
    return next((row["layer"] for row in rows if row[key] >= threshold), None)


def word(text):
    found = re.findall(r"[a-z]+", text.lower())
    return found[0] if found else ""


def same_tokens(engine, layers, maps, unit):
    """Readouts of EXP-001's word tokens (positions >= 1), including the model's verbalization."""
    tokens = []
    for sentence in SENTENCES:
        ids = engine.tokenizer.encode(sentence)
        states = engine.forward(ids, collect=True, logits=None).states
        for position in range(1, len(ids)):
            text = engine.token_text(ids[position])
            if word(text) and text.strip().isalpha():
                tokens.append((ids[position], word(text), states[:, position]))
    rows = []
    for layer in layers:
        w, b = maps[layer]["current"]
        vectors = np.stack([vector[layer] for _, _, vector in tokens])
        truth = np.array([token for token, _, _ in tokens])
        verbal = sum(word(communicate.verbalize(engine, vector[layer], layer)) == target
                     for _, target, vector in tokens)
        rows.append({
            "layer": layer,
            "nearest": float(np.mean(nearest(vectors, unit) == truth)),
            "verbalized": verbal / len(tokens),
            "current": float(np.mean(nearest(rms(vectors) @ w + b, unit) == truth)),
        })
    return {"word_tokens": len(tokens), "layers": rows}


def report(engine, meta, splits, chosen, results, same):
    pct = lambda v: f"{v:.0%}"  # noqa: E731
    print(f"# EXP-005 results: {engine.name}\n")
    print("| | |\n|---|---|")
    rows = [
        ("Generated (UTC)", meta["generated_utc"]),
        ("Model revision", f"`{engine.revision}`"),
        ("Weights fingerprint (SHA-256)", f"`{engine.fingerprint}`"),
        ("Architecture", f"{engine.model_type}, {engine.n_layers} layers, d_model {engine.d_model}"),
        ("Python / numpy / tokenizers", f"{meta['python']} / {meta['numpy']} / {meta['tokenizers']}"),
        ("Platform", f"{meta['platform']}, OPENBLAS_NUM_THREADS={meta['openblas_threads']}"),
    ]
    for key in ("alice", "sherlock"):
        b = meta["books"][key]
        rows.append((f"Text: {b['title']}", f"[Gutenberg #{BOOKS[key][1]}]({b['url']}), "
                     f"{b['tokens']} tokens; download SHA-256 `{b['sha256'][:16]}…`, "
                     f"cleaned text `{b['body_sha256'][:16]}…`"))
    rows += [
        ("Chunks (128 tokens, position 0 dropped)",
         f"fit {splits['fit']}, validation {splits['validation']} (Alice, first 80%); "
         f"held-out {splits['test']} (Alice, last 20%); out-of-domain {splits['ood']} (Sherlock)"),
        ("Ridge strength", "chosen per layer and target from "
         + ", ".join(f"{s:g}" for s in LAMBDAS) + " × mean input variance on validation chunks"),
    ]
    for key, value in rows:
        print(f"| {key} | {value} |")

    alice, sherlock = results["alice"]["layers"], results["sherlock"]["layers"]
    print("\n## Reading the next-token prediction: held-out Alice\n")
    print("| layer | logit lens agrees with final | linear shortcut agrees | logit lens KL (bits) | "
          "shortcut KL (bits) | logit lens next-token accuracy | shortcut next-token accuracy |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in alice:
        print(f"| {r['layer']} | {pct(r['lens_agrees'])} | {pct(r['shortcut_agrees'])} | "
              f"{r['lens_kl_bits']:.2f} | {r['shortcut_kl_bits']:.2f} | {pct(r['lens_next'])} | "
              f"{pct(r['shortcut_next'])} |")
    print(f"\nThe logit lens agrees with the final layer on at least half of the positions from layer "
          f"{first_layer(alice, 'lens_agrees', 0.5)}; the linear shortcut from layer "
          f"{first_layer(alice, 'shortcut_agrees', 0.5)}.\n")

    counts = results["alice"]["counts"]
    print("## Reading the current token: held-out Alice\n")
    print("| layer | nearest embedding | identity probe | identity probe, word tokens | "
          "identity probe, unseen types | control probe | control probe, unseen types | "
          "previous-token probe |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in alice:
        print(f"| {r['layer']} | {pct(r['nearest'])} | {pct(r['current'])} | {pct(r['current_words'])} | "
              f"{pct(r['current_unseen'])} | {pct(r['control'])} | {pct(r['control_unseen'])} | "
              f"{pct(r['previous'])} |")
    print(f"\n{counts['positions']} positions, {counts['word_positions']} of them word tokens; "
          f"{counts['unseen_positions']} positions hold a token type that never occurs in the "
          "training chunks.\n")

    counts = results["sherlock"]["counts"]
    print("## Out of domain: Sherlock Holmes\n")
    print("| layer | logit lens agrees | shortcut agrees | shortcut KL (bits) | identity probe | "
          "identity probe, unseen types | control probe | previous-token probe |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sherlock:
        print(f"| {r['layer']} | {pct(r['lens_agrees'])} | {pct(r['shortcut_agrees'])} | "
              f"{r['shortcut_kl_bits']:.2f} | {pct(r['current'])} | {pct(r['current_unseen'])} | "
              f"{pct(r['control'])} | {pct(r['previous'])} |")
    print(f"\n{counts['positions']} positions; {counts['unseen_positions']} hold a token type that never "
          "occurs in the training chunks.\n")

    print("## The same word tokens as EXP-001\n")
    print("Word tokens of EXP-001's six identity sentences, read with the identity probe fitted "
          "on Alice and with the two training-free readouts.\n")
    print("| layer | nearest embedding | verbalized by model | identity probe |")
    print("|---:|---:|---:|---:|")
    for r in same["layers"]:
        print(f"| {r['layer']} | {pct(r['nearest'])} | {pct(r['verbalized'])} | {pct(r['current'])} |")
    print(f"\n{same['word_tokens']} word tokens at positions 1 and later; EXP-001 also counts the "
          "sentence-initial words, which sit on the attention sink.\n")

    print("## Chosen ridge strengths\n")
    print("| layer | " + " | ".join(TARGETS) + " |")
    print("|---:|" + "---:|" * len(TARGETS))
    for layer, strengths in chosen.items():
        print(f"| {layer} | " + " | ".join(f"{strengths[t]:g}" for t in TARGETS) + " |")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layers", help="comma-separated layers (default: all)")
    parser.add_argument("--limit", type=int, help="use only the first N Alice chunks (smoke tests)")
    parser.add_argument("--json", metavar="PATH", help="also write every measurement to PATH")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    engine = load_engine(args.model, args.revision)
    layers = (sorted({int(v) for v in args.layers.split(",")}) if args.layers
              else list(range(engine.n_layers + 1)))
    if not all(0 <= layer <= engine.n_layers for layer in layers):
        parser.error(f"layers must be between 0 and {engine.n_layers}")
    meta = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "model": engine.name, "revision": engine.revision, "fingerprint": engine.fingerprint,
        "python": platform.python_version(), "numpy": np.__version__,
        "tokenizers": version("tokenizers"), "platform": f"{platform.system()} {platform.machine()}",
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"), "books": {},
    }
    chunks = {}
    for key in BOOKS:
        info, body = book(key)
        info["tokens"], chunks[key] = split_chunks(engine, body)
        meta["books"][key] = info
    alice = chunks["alice"][:args.limit] if args.limit else chunks["alice"]
    n_test = max(1, round(len(alice) * TEST_FRACTION))
    train, test = alice[:-n_test], alice[-n_test:]
    ood = chunks["sherlock"][OOD_SKIP:OOD_SKIP + n_test]
    fit = [c for i, c in enumerate(train) if i % VALIDATION_EVERY != VALIDATION_EVERY - 1]
    val = [c for i, c in enumerate(train) if i % VALIDATION_EVERY == VALIDATION_EVERY - 1]
    splits = {"fit": len(fit), "validation": len(val), "test": len(test), "ood": len(ood)}
    log(f"{engine.name}: {splits}, layers {layers[0]}..{layers[-1]}")

    unit = engine.unit_embeddings()
    perm = np.random.default_rng(SEED).permutation(engine.output_size)
    maps, chosen = fit_maps(engine, fit, val, layers, unit, perm)
    log("fitted all maps")
    seen = np.zeros(engine.output_size, dtype=bool)
    for chunk in train:
        seen[np.asarray(chunk[1:])] = True
    results = {
        "alice": evaluate(engine, test, layers, maps, unit, perm, seen, "held-out"),
        "sherlock": evaluate(engine, ood, layers, maps, unit, perm, seen, "out-of-domain"),
    }
    same = same_tokens(engine, layers, maps, unit)
    log("verbalized the EXP-001 tokens")
    report(engine, meta, splits, chosen, results, same)
    if args.json:
        record = {"experiment": "EXP-005", "provenance": meta, "splits": splits,
                  "settings": {"chunk": CHUNK, "test_fraction": TEST_FRACTION,
                               "validation_every": VALIDATION_EVERY, "ood_skip": OOD_SKIP,
                               "lambdas": LAMBDAS, "seed": SEED},
                  "chosen_lambda": {str(k): v for k, v in chosen.items()}, "results": results,
                  "same_tokens": same}
        Path(args.json).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
