"""EXP-001: baseline measurements of neuralese in a small open model.

Regenerates every number behind findings F-002 to F-007:

    pip install -e ".[local]"
    python experiments/EXP-001-smollm2-baseline/run.py > experiments/EXP-001-smollm2-baseline/results.md

Everything is greedy and deterministic for a fixed checkpoint. Other BLAS builds can
differ in the last digits; the qualitative pattern is what matters. The same protocol
runs on other models with --model/--revision; the atlas (EXP-004) adds --sweep-steps
and --json.
"""

import argparse
import json
import math
import os
import platform
import re
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()  # Must run before numpy loads its BLAS.

import numpy as np  # noqa: E402

from neuralese.lab import communicate, lens  # noqa: E402
from neuralese.lab.engine import log_softmax  # noqa: E402

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PROFILE_TEXT = "The Eiffel Tower is located in the city of Paris, which is the capital of France."
SENTENCES = [
    "The cat sat on the mat near the window.",
    "Scientists discovered a new species of frog in the rainforest.",
    "She played the violin at the concert last night.",
    "The river flows quickly through the narrow valley.",
    "My grandmother baked bread every Sunday morning.",
    "Engineers built a bridge across the wide canyon.",
]
ANALOGIES = [
    ("king - man + woman", "queen"), ("uncle - man + woman", "aunt"),
    ("brother - man + woman", "sister"), ("actor - man + woman", "actress"),
    ("Paris - France + Japan", "Tokyo"), ("Paris - France + Italy", "Rome"),
    ("Berlin - Germany + Spain", "Madrid"), ("bigger - big + small", "smaller"),
    ("walking - walk + swim", "swimming"), ("cats - cat + dog", "dogs"),
]
INJECTIONS = [
    ("king - man + woman", "The {} wore a golden crown and"),
    ("Paris - France + Italy", "I flew to {} and visited"),
    ("ocean", "My favourite place is the {} because"),
]
DEPTH_SWEEP = [
    ("king - man + woman", "The {} wore a golden crown and"),
    ("Paris - France + Italy", "I flew to {} and visited"),
]


def word(text):
    found = re.findall(r"[a-z]+", text.lower())
    return found[0] if found else ""


def cell(text):
    return text.replace("\n", " ").replace("|", "\\|").strip()


def provenance(engine):
    record = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "model": engine.name, "revision": engine.revision, "fingerprint": engine.fingerprint,
        "model_type": engine.model_type, "layers": engine.n_layers, "d_model": engine.d_model,
        "python": platform.python_version(), "numpy": np.__version__,
        "tokenizers": version("tokenizers"), "platform": f"{platform.system()} {platform.machine()}",
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    print(f"# EXP-001 results: {engine.name}\n")
    print("| | |\n|---|---|")
    rows = [
        ("Generated (UTC)", record["generated_utc"]),
        ("Model revision", f"`{engine.revision}`"),
        ("Weights fingerprint (SHA-256)", f"`{engine.fingerprint}`"),
        ("Architecture", f"{engine.model_type}, {engine.n_layers} layers, d_model {engine.d_model}"),
        ("Python / numpy / tokenizers",
         f"{platform.python_version()} / {np.__version__} / {version('tokenizers')}"),
        ("Platform", f"{platform.system()} {platform.machine()}, "
                     f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}"),
    ]
    for key, value in rows:
        print(f"| {key} | {value} |")
    print()
    return record


def profile(engine):
    result = lens.layer_profile(engine, PROFILE_TEXT)
    print(f"## Layer profile (F-002, F-003, F-004)\n\nText: {PROFILE_TEXT!r} "
          f"({len(result['tokens'])} tokens)\n")
    print("| layer | current-token median rank | next-token median rank | agrees with final | "
          "KL to final (bits) | anisotropy | norm pos 0 | norm others |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in result["layers"]:
        print(f"| {row['layer']} | {row['current_token_median_rank']:.0f} | "
              f"{row['next_token_median_rank']:.0f} | {row['agrees_with_final']:.0%} | "
              f"{row['kl_to_final_bits']:.1f} | {row['anisotropy']:.2f} | "
              f"{row['norm_position_0']:.0f} | {row['norm_other_positions']:.0f} |")
    summary = result["summary"]
    print(f"\nThe current token stays the nearest input embedding through layer "
          f"{summary['identity_until_layer']}; the logit lens agrees with the final layer on at "
          f"least half of the positions from layer {summary['prediction_from_layer']}.\n")
    return {"text": PROFILE_TEXT, **{k: result[k] for k in ("tokens", "layers", "summary")}}


def lens_agreement(engine, captured, layers):
    """JSON-only: logit-lens agreement with the final layer and KL on the sentences."""
    finals = [log_softmax(engine.unembed(states[-1])) for _, states in captured]
    rows = {}
    for layer in layers:
        agree = kl = count = 0
        for (_, states), final in zip(captured, finals):
            logprobs = log_softmax(engine.unembed(states[layer]))
            agree += int((logprobs.argmax(-1) == final.argmax(-1)).sum())
            kl += float((np.exp(final) * (final - logprobs)).sum()) / math.log(2)
            count += len(final)
        rows[layer] = {"agrees_with_final": agree / count, "kl_to_final_bits": max(0.0, kl / count)}
    return rows


def identity_survival(engine, layers):
    print("## Token identity across depth (F-005)\n")
    print("Each word token's residual vector is read back three ways.\n")
    print("| layer | nearest embedding | verbalized by model | logit lens = actual next token |")
    print("|---:|---:|---:|---:|")
    captured = [lens.capture(engine, sentence) for sentence in SENTENCES]
    unit = engine.unit_embeddings()
    agreement = lens_agreement(engine, captured, layers)
    rows = []
    for layer in layers:
        nearest = verbal = total = next_hits = next_total = 0
        for ids, states in captured:
            for position, token_id in enumerate(ids):
                vector = states[layer][position]
                if position + 1 < len(ids):
                    lens_top = int(np.argmax(engine.unembed(vector[None])[0]))
                    next_hits += lens_top == ids[position + 1]
                    next_total += 1
                target = word(engine.token_text(token_id))
                if not target or not engine.token_text(token_id).strip().isalpha():
                    continue
                total += 1
                nearest += int(np.argmax(unit @ (vector / np.linalg.norm(vector)))) == token_id
                verbal += word(communicate.verbalize(engine, vector, layer)) == target
        print(f"| {layer} | {nearest / total:.0%} | {verbal / total:.0%} | {next_hits / next_total:.0%} |")
        rows.append({"layer": layer, "nearest_embedding": nearest / total, "verbalized": verbal / total,
                     "lens_next_token": next_hits / next_total, **agreement[layer]})
    print(f"\n{total} word tokens from {len(SENTENCES)} sentences; the next-token column uses "
          f"all {next_total} positions that have a successor.\n")
    return {"sentences": SENTENCES, "word_tokens": total, "positions": next_total, "layers": rows}


def analogies(engine):
    print("## Concept algebra in the input-embedding space, layer 0 (F-006)\n")
    print("| expression | expected | top-1, inputs excluded | top-1, inputs allowed | verbalized |")
    print("|---|---|---|---|---|")
    hits = {"excluded": 0, "allowed": 0, "verbal": 0}
    rows = []
    for expression, expected in ANALOGIES:
        result = communicate.compose(engine, expression, 0, top_k=3)
        excluded = result["readout"]["nearest_tokens"][0]["token"]
        allowed = result["nearest_including_inputs"][0]["token"]
        verbal = result["readout"]["verbalization"]
        hits["excluded"] += word(excluded) == expected.lower()
        hits["allowed"] += word(allowed) == expected.lower()
        hits["verbal"] += word(verbal) == expected.lower()
        print(f"| `{expression}` | {expected} | {cell(excluded)} | {cell(allowed)} | {cell(verbal)} |")
        rows.append({"expression": expression, "expected": expected, "excluded": excluded,
                     "allowed": allowed, "verbalized": verbal})
    n = len(ANALOGIES)
    print(f"\nCorrect: {hits['excluded']}/{n} with inputs excluded, {hits['allowed']}/{n} with inputs "
          f"allowed, {hits['verbal']}/{n} verbalized.\n")
    return {"rows": rows, "correct": hits, "count": n}


def injections(engine):
    print("## Injecting composed vectors at layer 0 versus a placeholder baseline (F-007)\n")
    print("| expression | template | with vector | placeholder only |")
    print("|---|---|---|---|")
    rows = []
    for expression, template in INJECTIONS:
        result = communicate.compose(engine, expression, 0, into=template, max_new_tokens=12,
                                     verbal=False)["injection"]
        print(f"| `{expression}` | `{template}` | {cell(result['with_vector'])} | "
              f"{cell(result['without_vector'])} |")
        rows.append({"expression": expression, "template": template,
                     "with_vector": result["with_vector"], "without_vector": result["without_vector"]})
    print()
    return rows


def depth_sweep(engine, layers):
    print("## Composition and injection across depth (F-007)\n")
    print("Concepts above layer 0 are the last-token residual of \"The word <concept>\".\n")
    print("| expression | layer | nearest token (cosine), inputs excluded | logit lens top-1 | "
          "verbalized | injected continuation |")
    print("|---|---:|---|---|---|---|")
    rows = []
    for expression, template in DEPTH_SWEEP:
        for layer in layers:
            result = communicate.compose(engine, expression, layer, into=template, max_new_tokens=10)
            readout = result["readout"]
            nearest = readout["nearest_tokens"][0]
            print(f"| `{expression}` | {layer} | {cell(nearest['token'])} ({nearest['cosine']:.2f}) | "
                  f"{cell(readout['logit_lens'][0]['token'])} | {cell(readout['verbalization'])} | "
                  f"{cell(result['injection']['with_vector'])} |")
            rows.append({
                "expression": expression, "template": template, "layer": layer,
                "nearest": nearest["token"], "cosine": nearest["cosine"],
                "logit_lens": readout["logit_lens"][0]["token"],
                "verbalized": readout["verbalization"],
                "with_vector": result["injection"]["with_vector"],
                "without_vector": result["injection"]["without_vector"],
            })
    print("\nTemplates: " + "; ".join(f"`{e}` into `{t}`" for e, t in DEPTH_SWEEP) + ".\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--sweep-steps", type=int, metavar="N",
                        help="sweep N evenly spaced layers from 0 instead of layers 0, 4, ..., 24")
    parser.add_argument("--json", metavar="PATH", help="also write every measurement to PATH")
    args = parser.parse_args()
    if args.sweep_steps is not None and args.sweep_steps < 1:
        parser.error("--sweep-steps must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    engine = load_engine(args.model, args.revision)
    record = {"experiment": "EXP-001", "provenance": provenance(engine)}
    record["profile"] = profile(engine)
    step = max(1, engine.n_layers // 10)
    record["identity"] = identity_survival(
        engine, sorted({0, 1, 2, 4, 6, *range(0, engine.n_layers + 1, step), engine.n_layers}))
    record["analogies"] = analogies(engine)
    record["injections"] = injections(engine)
    if args.sweep_steps:
        sweep = sorted({round(k * engine.n_layers / args.sweep_steps) for k in range(args.sweep_steps)})
    else:
        sweep = sorted({0, 4, 8, 12, 16, 20, 24} & set(range(engine.n_layers + 1)))
    record["depth_sweep"] = depth_sweep(engine, sweep)
    if args.json:
        Path(args.json).write_text(
            json.dumps(record, indent=1, ensure_ascii=False,
                       default=lambda value: value.item() if hasattr(value, "item") else str(value))
            + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
