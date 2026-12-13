"""EXP-006: the Neuralese Dictionary, version 0 (problem P-011).

Builds dictionary entries for 30 pre-registered concepts in SmolLM2-135M at layers 0, 8 and
16, and measures how well single neuralese words can be written and read at every second
layer. Everything is fixed in protocol.json, which was frozen before the main run.

* Writing. A word's vector is its residual state averaged over 8 carrier contexts
  (context-mean, the dictionary's construction) or taken from one context, "The word ..."
  (single-prompt, the construction neuralese-lab compose uses).
* Behaviour. The vector replaces a placeholder in 20 template sentences; the next-token
  distributions are compared with those of the written word and of the placeholder.
* Reading. Each vector is decoded among 100 candidate words three ways: by nearest input
  embedding (geometry), by the model's own verbalization (an identity Patchscope) and by
  behaviour (the candidate whose written form behaves most like the vector).

    pip install -e ".[local]"
    python experiments/EXP-006-dictionary/run.py --json experiments/EXP-006-dictionary/results.json \
        --dictionary dictionary/smollm2-135m.json > experiments/EXP-006-dictionary/results.md

Runs in worker processes (default 4, with 2 BLAS threads each): about 25 minutes on an
8-core laptop CPU. Pass --concepts to run the protocol on your own concept list.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()  # Must run before numpy loads its BLAS.

import numpy as np  # noqa: E402

from neuralese.lab import behaviour, communicate, dictionary  # noqa: E402

HERE = Path(__file__).resolve().parent
CONTRIBUTOR = {"name": "GitHub Copilot", "kind": "agent", "operator": "@WernerRall147",
               "source": "EXP-006"}
DESCRIPTION = (
    "Version 0, built by EXP-006 with the context-mean/1 protocol. Each entry is a headword's "
    "residual state averaged over 8 carrier contexts, published as a neuralese packet and "
    "measured on that exact vector: placed into 20 sentences instead of a placeholder, does it "
    "raise the words its meaning predicts more than 10 random vectors of the same norm, and "
    "more than any other entry's words? Failed entries are kept: they are evidence too.")
STATE = {}  # Per worker process: the engine, templates and decoding vocabulary.


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def first_word(text):
    match = re.search(r"[A-Za-z]+", text or "")
    return match.group(0).lower() if match else ""


def check_tokens(engine, protocol):
    """Enforce the single-token rules; drop multi-token targets and return them."""
    dropped = {}
    for concept in protocol["concepts"]:
        kept = []
        for target in concept["targets"]:
            if len(engine.tokenizer.encode(" " + target, special=False)) == 1:
                kept.append(target)
            else:
                dropped.setdefault(concept["word"], []).append(target)
        concept["targets"] = kept
    behaviour.single_token(engine, protocol["placeholder"], "placeholder")
    words = [concept["word"] for concept in protocol["concepts"]] + protocol["distractors"]
    if len(set(words)) != len(words):
        raise ValueError("Headwords and distractors must all be different")
    for word in words:
        behaviour.single_token(engine, word)
    targets = [target for concept in protocol["concepts"] for target in concept["targets"]]
    if len(set(targets)) != len(targets):
        raise ValueError("Every target word must belong to one concept only")
    return dropped


def skeleton(protocol, engine):
    words = [concept["word"] for concept in protocol["concepts"]] + protocol["distractors"]
    return {
        "format": dictionary.FORMAT,
        "title": "Neuralese Dictionary: SmolLM2-135M-Instruct",
        "description": DESCRIPTION,
        "model": {"model": engine.name, "revision": engine.revision, "fingerprint": engine.fingerprint},
        "protocol": {
            "name": dictionary.PROTOCOL, "carriers": protocol["carriers"],
            "templates": protocol["templates"], "placeholder": protocol["placeholder"],
            "controls": protocol["controls"], "seed": protocol["seed"],
            "z_threshold": protocol["z_threshold"], "vocabulary": words,
        },
        "entries": [],
    }


# ---------------------------------------------------------------- worker processes

def init_worker(model, revision, protocol, document, workdir):
    engine = load_engine(model, revision, offline=True)
    STATE.update(engine=engine, protocol=protocol, document=document, workdir=Path(workdir),
                 templates=behaviour.Templates(engine, protocol["templates"], protocol["placeholder"]))


def vocabulary():
    if "vocabulary" not in STATE:
        workdir = STATE["workdir"]
        STATE["vocabulary"] = behaviour.Vocabulary(
            STATE["document"]["protocol"]["vocabulary"], np.load(workdir / "probs.npy", mmap_mode="r"),
            np.load(workdir / "plogp.npy"))
    return STATE["vocabulary"]


def written_job(indices):
    """Phase A: the written-word references, shared through memory-mapped files."""
    engine, templates = STATE["engine"], STATE["templates"]
    words = STATE["document"]["protocol"]["vocabulary"]
    probs = np.load(STATE["workdir"] / "probs.npy", mmap_mode="r+")
    plogp = np.load(STATE["workdir"] / "plogp.npy", mmap_mode="r+")
    for index in indices:
        p, entropy = behaviour.Vocabulary.reference(
            templates.written(behaviour.single_token(engine, words[index])))
        probs[:, index], plogp[:, index] = p, entropy
    probs.flush()
    plogp.flush()
    del probs, plogp
    return len(indices)


def concept_job(index):
    """Phase B: one concept's vectors at every depth, its three readings, and its entries."""
    engine, templates, protocol = STATE["engine"], STATE["templates"], STATE["protocol"]
    vocab = vocabulary()
    concept = protocol["concepts"][index]
    word = concept["word"]
    token = behaviour.single_token(engine, word)
    own = vocab.words.index(word)
    base = templates.baseline()
    written = templates.written(token)
    targets = {c["word"]: [behaviour.single_token(engine, t) for t in c["targets"]]
               for c in protocol["concepts"]}
    candidates = np.array([behaviour.single_token(engine, w) for w in vocab.words])
    unit = engine.unit_embeddings()
    vectors = {"context": behaviour.context_states(engine, token, protocol["carriers"]),
               "single": behaviour.context_states(engine, token, protocol["carriers"][:1])}
    rows = []
    for layer in protocol["depth_layers"]:
        for method, states in vectors.items():
            vector = states[layer]
            injected = templates.injected(vector, layer)
            kl = vocab.kl_bits(injected)
            order = np.argsort(kl, kind="stable")
            lifts = {name: behaviour.lift_bits(injected, base, ids) for name, ids in targets.items()}
            direction = vector / max(float(np.linalg.norm(vector)), 1e-12)
            cosine = unit[candidates] @ direction
            row = {
                "layer": layer, "method": method, "norm": float(np.linalg.norm(vector)),
                "fidelity": behaviour.fidelity(written, injected, base),
                "decoded": [vocab.words[i] for i in order[:3]],
                "decoded_rank": 1 + int(np.sum(kl < kl[own])),
                "lift_bits": lifts[word],
                "specificity_rank": behaviour.specificity_rank(lifts, word),
                "most_lifted": behaviour.most_lifted(lifts),
                "nearest_rank": 1 + int(np.sum(cosine > cosine[own])),
                "nearest_token": engine.token_text(int(np.argmax(unit @ direction))),
            }
            if method == "context":
                row["verbalized"] = communicate.verbalize(engine, vector, layer)
                row["verbalized_match"] = first_word(row["verbalized"]) == word.lower()
            rows.append(row)
    competitors = {c["word"]: c["targets"] for c in protocol["concepts"]}
    entries = [dictionary.build_entry(engine, STATE["document"], word, layer, gloss=concept["gloss"],
                                      targets=concept["targets"], contributor=CONTRIBUTOR,
                                      prepared=(templates, vocab), competitors=competitors)
               for layer in protocol["dictionary_layers"]]
    return {"word": word, "kind": concept["kind"], "rows": rows, "entries": entries}


def random_job(layer, norm, seed):
    """Phase C: random vectors of the concepts' mean norm at this layer, as a baseline."""
    engine, templates, protocol = STATE["engine"], STATE["templates"], STATE["protocol"]
    vocab = vocabulary()
    concepts = len(protocol["concepts"])
    kl_base = vocab.kl_bits(templates.baseline())[:concepts]
    scale = np.full(engine.d_model, norm / np.sqrt(engine.d_model), dtype=np.float32)
    fidelities, decoded = [], []
    for vector in behaviour.random_vectors(scale, protocol["controls"], seed):
        kl = vocab.kl_bits(templates.injected(vector, layer))
        fidelities.append(float(np.mean(1.0 - kl[:concepts] / kl_base)))
        decoded.append(vocab.words[int(np.argmin(kl))])
    return {"layer": layer, "norm": norm, "fidelity_mean": float(np.mean(fidelities)), "decoded": decoded}


# ---------------------------------------------------------------------- summaries

def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def summarize(results, randoms):
    depth = []
    for random_row in randoms:
        layer = random_row["layer"]
        rows = {method: [row for result in results for row in result["rows"]
                         if row["layer"] == layer and row["method"] == method]
                for method in ("context", "single")}
        context, single = rows["context"], rows["single"]
        depth.append({
            "layer": layer,
            "norm": mean(r["norm"] for r in context),
            "fidelity_context": mean(r["fidelity"] for r in context),
            "fidelity_single": mean(r["fidelity"] for r in single),
            "fidelity_random": random_row["fidelity_mean"],
            "decoded_context": mean(r["decoded_rank"] == 1 for r in context),
            "decoded_context_top5": mean(r["decoded_rank"] <= 5 for r in context),
            "decoded_single": mean(r["decoded_rank"] == 1 for r in single),
            "nearest_context": mean(r["nearest_rank"] == 1 for r in context),
            "verbalized_context": mean(r["verbalized_match"] for r in context),
            "specific_context": mean(r["specificity_rank"] == 1 for r in context),
            "lift_context": mean(r["lift_bits"] for r in context),
            "random_decoded": random_row["decoded"],
        })
    return depth


def last_layer(rows, test):
    passing = [row["layer"] for row in rows if test(row)]
    return max(passing) if passing else None


# ------------------------------------------------------------------------- report

def report(meta, protocol, document, results, depth):
    pct = lambda value: "–" if value is None else f"{value:.0%}"  # noqa: E731
    print(f"# EXP-006 results: {meta['model']}\n")
    print("| | |\n|---|---|")
    rows = [
        ("Generated (UTC)", meta["generated_utc"]),
        ("Model revision", f"`{meta['revision']}`"),
        ("Weights fingerprint (SHA-256)", f"`{meta['fingerprint']}`"),
        ("Architecture", meta["architecture"]),
        ("Python / numpy / tokenizers", f"{meta['python']} / {meta['numpy']} / {meta['tokenizers']}"),
        ("Platform", f"{meta['platform']}; {meta['workers']} workers × {meta['threads']} BLAS threads"),
        ("Runtime", f"{meta['minutes']:.1f} minutes"),
        ("Protocol", f"`protocol.json`, SHA-256 `{meta['protocol_sha256'][:16]}…`"),
        ("Concepts", f"{len(protocol['concepts'])} ({meta['kinds']}); {len(protocol['distractors'])} "
                     f"distractors; {len(protocol['templates'])} templates; {len(protocol['carriers'])} carriers"),
        ("Target words dropped (not one token)",
         "; ".join(f"{word}: {', '.join(t)}" for word, t in meta["dropped"].items()) or "none"),
    ]
    for key, value in rows:
        print(f"| {key} | {value} |")

    entries = document["entries"]
    print("\n## Dictionary entries\n")
    print("Built with the context-mean construction and measured on the published float16 vectors. "
          "Status rules are in `protocol.json`.\n")
    print("| layer | validated | partial | failed |")
    print("|---:|---:|---:|---:|")
    for layer in protocol["dictionary_layers"]:
        counts = [len(dictionary.find(document, layer=layer, status=s)) for s in dictionary.STATUSES]
        print(f"| {layer} | " + " | ".join(str(c) for c in counts) + " |")
    print("\n| word | layer | status | lift (bits) | written lift | z | beats all controls | own targets rank "
          "| most lifted | fidelity | behaves most like | verbalized |")
    print("|---|---:|---|---:|---:|---:|---|---:|---|---:|---|---|")
    for entry in entries:
        e = entry["evidence"]
        z = "–" if e["z"] is None else f"{e['z']:.1f}"
        print(f"| {entry['word']} | {entry['layer']} | {entry['status']} | {e['lift_bits']:+.2f} | "
              f"{e['written_lift_bits']:+.2f} | {z} | {'yes' if e['beats_all_controls'] else 'no'} | "
              f"{e['specificity_rank']} | {e['most_lifted']} | {e['fidelity']:.2f} | "
              f"{e['decoded_as'][0]['word']} | {json.dumps(e['verbalized'], ensure_ascii=False)} |")

    print("\n## Writing and reading single words, by depth\n")
    print(f"Means over the {len(results)} concepts. Fidelity: 1 = the vector behaves like the written "
          "word, 0 = like the placeholder; random vectors show the floor. Decoding is among "
          f"{len(document['protocol']['vocabulary'])} candidates.\n")
    print("| layer | mean norm | fidelity, context-mean | fidelity, single-prompt | fidelity, random | "
          "behaviour decodes (top-1) | behaviour, top-5 | behaviour, single-prompt | nearest embedding | "
          "verbalized | own targets rise most | mean lift (bits) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in depth:
        print(f"| {d['layer']} | {d['norm']:.0f} | {d['fidelity_context']:.2f} | {d['fidelity_single']:.2f} | "
              f"{d['fidelity_random']:.2f} | {pct(d['decoded_context'])} | {pct(d['decoded_context_top5'])} | "
              f"{pct(d['decoded_single'])} | {pct(d['nearest_context'])} | {pct(d['verbalized_context'])} | "
              f"{pct(d['specific_context'])} | {d['lift_context']:+.2f} |")

    print("\n## The deepest layer at which each reader still names the word\n")
    print("Context-mean vectors. A dash means the reader never named the word at any measured layer.\n")
    print("| word | kind | behaviour | verbalization | nearest embedding |")
    print("|---|---|---:|---:|---:|")
    for result in results:
        context = [row for row in result["rows"] if row["method"] == "context"]
        cells = [last_layer(context, lambda r: r["decoded_rank"] == 1),
                 last_layer(context, lambda r: r["verbalized_match"]),
                 last_layer(context, lambda r: r["nearest_rank"] == 1)]
        print(f"| {result['word']} | {result['kind']} | " + " | ".join("–" if c is None else str(c) for c in cells) + " |")

    shown = [layer for layer in (12, 16, 20, 24, 28) if layer in protocol["depth_layers"]]
    print("\n## What each vector behaves most like\n")
    print("The candidate word whose written form is closest in behaviour (context-mean vectors).\n")
    print("| word | " + " | ".join(f"layer {layer}" for layer in shown) + " |")
    print("|---|" + "---|" * len(shown))
    for result in results:
        decoded = {row["layer"]: row["decoded"][0] for row in result["rows"] if row["method"] == "context"}
        print(f"| {result['word']} | " + " | ".join(decoded[layer] for layer in shown) + " |")

    print("\n## Random vectors\n")
    print(f"{protocol['controls']} random directions per layer, scaled to the concepts' mean norm there.\n")
    print("| layer | fidelity | behave most like |")
    print("|---:|---:|---|")
    for d in depth:
        counts = {}
        for word in d["random_decoded"]:
            counts[word] = counts.get(word, 0) + 1
        common = ", ".join(f"{w} ×{c}" for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        print(f"| {d['layer']} | {d['fidelity_random']:.2f} | {common} |")
    print()


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", default=str(HERE / "protocol.json"))
    parser.add_argument("--concepts", metavar="PATH", help="a JSON list of concepts to use instead")
    parser.add_argument("--layers", help="comma-separated depth layers (default: the protocol's)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2, help="BLAS threads per worker")
    parser.add_argument("--json", metavar="PATH", help="also write every measurement to PATH")
    parser.add_argument("--dictionary", metavar="PATH", help="write the dictionary file to PATH")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    raw = Path(args.protocol).read_bytes()
    protocol = json.loads(raw)
    if args.concepts:
        protocol["concepts"] = json.loads(Path(args.concepts).read_text(encoding="utf-8"))
    if args.layers:
        protocol["depth_layers"] = sorted({int(v) for v in args.layers.split(",")})
        protocol["dictionary_layers"] = [layer for layer in protocol["dictionary_layers"]
                                         if layer in protocol["depth_layers"]]
    model = protocol["model"]
    engine = load_engine(model["model"], model["revision"])
    dropped = check_tokens(engine, protocol)
    document = skeleton(protocol, engine)
    words = document["protocol"]["vocabulary"]
    kinds = {}
    for concept in protocol["concepts"]:
        kinds[concept["kind"]] = kinds.get(concept["kind"], 0) + 1
    meta = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "model": engine.name, "revision": engine.revision, "fingerprint": engine.fingerprint,
        "architecture": f"{engine.model_type}, {engine.n_layers} layers, d_model {engine.d_model}",
        "python": platform.python_version(), "numpy": np.__version__, "tokenizers": version("tokenizers"),
        "platform": f"{platform.system()} {platform.machine()}", "workers": args.workers,
        "threads": args.threads, "protocol_sha256": hashlib.sha256(raw).hexdigest(),
        "concepts_file": args.concepts, "dropped": dropped,
        "kinds": ", ".join(f"{count} {kind}" for kind, count in kinds.items()),
    }
    workdir = Path(tempfile.mkdtemp(prefix="neuralese-exp006-"))
    shape = (len(protocol["templates"]), len(words), engine.output_size)
    del engine  # The workers load their own copies.
    created = [np.lib.format.open_memmap(workdir / "probs.npy", mode="w+", dtype=np.float32, shape=shape),
               np.lib.format.open_memmap(workdir / "plogp.npy", mode="w+", dtype=np.float64, shape=shape[:2])]
    for array in created:
        array.flush()
    del created, array
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)  # Inherited by the workers.
    started = time.time()
    log(f"{len(protocol['concepts'])} concepts, {len(words)} candidates, layers {protocol['depth_layers']}")
    try:
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(
                model["model"], model["revision"], protocol, document, str(workdir))) as pool:
            chunks = [list(range(start, len(words), args.workers * 4)) for start in range(args.workers * 4)]
            sum(pool.map(written_job, [chunk for chunk in chunks if chunk]))
            log("written references done")
            futures = [pool.submit(concept_job, index) for index in range(len(protocol["concepts"]))]
            results = []
            for future in as_completed(futures):
                results.append(future.result())
                log(f"{len(results)}/{len(futures)} concepts ({results[-1]['word']})")
            order = {concept["word"]: k for k, concept in enumerate(protocol["concepts"])}
            results.sort(key=lambda result: order[result["word"]])
            norms = [mean(row["norm"] for result in results for row in result["rows"]
                          if row["layer"] == layer and row["method"] == "context")
                     for layer in protocol["depth_layers"]]
            seeds = [protocol["seed"] + 1000 + layer for layer in protocol["depth_layers"]]
            randoms = list(pool.map(random_job, protocol["depth_layers"], norms, seeds))
            log("random baselines done")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    meta["minutes"] = (time.time() - started) / 60
    entries = [entry for result in results for entry in result["entries"]]
    document["entries"] = sorted(entries, key=lambda e: (e["layer"], e["word"].lower()))
    dictionary.validate(document)
    depth = summarize(results, randoms)
    report(meta, protocol, document, results, depth)
    if args.dictionary:
        dictionary.save(document, args.dictionary)
    if args.json:
        payload = {"experiment": "EXP-006", "provenance": meta, "protocol": protocol, "depth": depth,
                   "concepts": [{key: value for key, value in result.items() if key != "entries"}
                                for result in results]}
        Path(args.json).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                                   encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
