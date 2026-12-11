"""EXP-002: check the numpy engine against independent implementations of the same models.

1. The official fp32 ONNX export of SmolLM2-135M-Instruct (or, with --onnx-model,
   SmolLM2-360M-Instruct), run with ONNX Runtime (CPU).
2. Optionally, Ollama serving the same weights (llama.cpp), one or more tags per model.
   The script records whether Ollama ran each tag on CPU or GPU, and compares greedy
   continuations across backends.

    pip install -e ".[local]" onnxruntime
    python experiments/EXP-002-engine-validation/run.py \
        --ollama HuggingFaceTB/SmolLM2-135M-Instruct=smollm2:135m \
        --ollama HuggingFaceTB/SmolLM2-135M-Instruct=smollm2-cpu

Each --ollama value is REPO=OLLAMA_TAG; revisions are pinned in PINNED below (other
repositories use main). See README.md for creating the CPU-only tag. The ONNX file
(540 MB for SmolLM2-135M, 1.45 GB for SmolLM2-360M) is downloaded once from the pinned
commit, verified against a pinned SHA-256 and cached next to the model weights.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
import urllib.request
from datetime import datetime, timezone

from neuralese.lab.cli import configure_threads, load_engine

configure_threads()  # Must run before numpy loads its BLAS.

import numpy as np  # noqa: E402

from neuralese.lab import client, transcript, verify  # noqa: E402
from neuralese.lab.engine import log_softmax  # noqa: E402
from neuralese.lab.weights import cache_root  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PINNED = {
    MODEL: REVISION,
    "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
}
ONNX_SHA256 = {
    MODEL: "1e790f1d6fac94097a6516ed1f07c29049097271d536d538562cd31ffc011a71",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "cf419c37a4f6073a325028245d4cae2e6135765f0f2841dbe6f48c8cd261bbcd",
}
OLLAMA = client.DEFAULT_BASE_URLS["ollama-generate"]
PROMPTS = [
    "The capital of France is",
    "Once upon a time, there was a little",
    "1, 2, 3, 4,",
    "Once upon a time, there was a little girl who lived in a village near the forest. " * 6,
]


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def onnx_file(model=MODEL):
    revision, expected = PINNED[model], ONNX_SHA256[model]
    target = cache_root() / "onnx" / model.replace("/", "--") / revision / "model.onnx"
    if target.is_file() and _sha256(target) == expected:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{model}/resolve/{revision}/onnx/model.onnx"
    print(f"Downloading {url} ...", file=sys.stderr)
    partial = target.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as handle:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            handle.write(chunk)
    if digest.hexdigest() != expected:
        partial.unlink()
        raise SystemExit("ONNX download failed SHA-256 verification")
    partial.replace(target)
    return target


def compare_onnx(engine, path):
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [item.name for item in session.get_inputs()]
    print(f"## numpy engine vs fp32 ONNX export (ONNX Runtime {onnxruntime.__version__}, CPU)\n")
    print("Every position of every prompt; Δ is measured on the reference's top-10 tokens.\n")
    print("| tokens | max \\|Δ log p\\| | max KL (nats) | identical top-10 set |")
    print("|---:|---:|---:|---:|")
    for prompt in PROMPTS:
        ids = engine.encode(prompt)
        count = len(ids)
        feed = {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, count), dtype=np.int64),
            "position_ids": np.arange(count, dtype=np.int64)[None],
        }
        for name in names:
            if name.startswith("past_key_values"):
                feed[name] = np.zeros((1, engine.n_kv, 0, engine.head_dim), dtype=np.float32)
        reference = log_softmax(session.run(["logits"], feed)[0][0].astype(np.float64))
        mine = log_softmax(engine.forward(ids, logits="all").logits.astype(np.float64))
        top = np.argsort(-reference, axis=-1)[:, :10]
        delta = np.abs(np.take_along_axis(reference, top, -1) - np.take_along_axis(mine, top, -1))
        kl = (np.exp(reference) * (reference - mine)).sum(-1)
        same = np.mean([set(top[i]) == set(np.argsort(-mine[i])[:10]) for i in range(count)])
        print(f"| {count} | {delta.max():.1e} | {kl.max():.1e} | {same:.0%} |")
    print()


def ollama_json(path):
    with urllib.request.urlopen(OLLAMA + path, timeout=30) as response:
        return json.load(response)


def _full_tag(tag):
    return tag if ":" in tag else tag + ":latest"


def placement(tag):
    for model in ollama_json("/api/ps").get("models", []):
        if _full_tag(tag) in (_full_tag(model.get("name", "")), _full_tag(model.get("model", ""))):
            size, vram = model.get("size") or 0, model.get("size_vram") or 0
            if not vram:
                return "CPU"
            return "GPU" if vram >= size else f"GPU {vram / size:.0%}"
    return "unknown"


def unload(tag):
    body = json.dumps({"model": tag, "keep_alive": 0}).encode()
    request = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            response.read()
    except OSError:
        pass


CRASHES = []


def resilient(tag, action, attempts=6):
    """Retry after Ollama runner crashes, which are counted and reported, not hidden."""
    for attempt in range(attempts):
        try:
            return action()
        except client.FetchError as exc:
            if "model runner has unexpectedly stopped" not in str(exc) or attempt == attempts - 1:
                raise
            CRASHES.append(tag)
            unload(tag)
            time.sleep(3 * (attempt + 1))


def continuation(tag, prompt, tokens=8):
    path, body = client.build_request("ollama-generate", tag, prompt, top_logprobs=0,
                                      max_tokens=tokens)
    return client.fetch(OLLAMA, "ollama-generate", path, body)["response"]["response"]


def compare_ollama(pairs):
    print(f"## numpy engine vs Ollama {ollama_json('/api/version')['version']} (llama.cpp)\n")
    print("Next-token log-probabilities of the top 8 tokens, then 8 greedy tokens per backend "
          "(temperature 0). Each tag is unloaded before the next is tested.\n")
    for repo in dict.fromkeys(repo for repo, _ in pairs):
        revision = PINNED.get(repo, "main")
        engine = load_engine(repo, revision)
        tags = [tag for name, tag in pairs if name == repo]
        rows, texts = [], {}
        for tag in tags:
            result = resilient(tag, lambda: verify.against_ollama(engine, tag, OLLAMA, PROMPTS))
            where = placement(tag)
            texts[tag] = [resilient(tag, lambda p=prompt: continuation(tag, p)) for prompt in PROMPTS[:3]]
            unload(tag)
            worst = max(row["max_abs_logprob_diff"] or 0 for row in result["prompts"])
            rows.append((tag, where, worst, all(r["same_top1"] for r in result["prompts"]),
                         all(r["same_order"] for r in result["prompts"])))
        print(f"### {repo} @ `{engine.revision}`\n")
        print("| Ollama tag | runner | max \\|Δ log p\\| | same top-1 on every prompt | "
              "same top-8 order on every prompt |")
        print("|---|---|---:|---|---|")
        for tag, where, worst, top1, order in rows:
            print(f"| `{tag}` | {where} | {worst:.4f} | {top1} | {order} |")
        print("\n| prompt | numpy engine | " + " | ".join(f"`{tag}`" for tag in tags) + " |")
        print("|---|---|" + "---|" * len(tags))
        for index, prompt in enumerate(PROMPTS[:3]):
            steps = engine.generate(engine.encode(prompt), 8, stop_ids=())
            mine = "".join(step["token"] for step in steps)
            cells = [json.dumps(text, ensure_ascii=False)
                     for text in [mine, *(texts[tag][index] for tag in tags)]]
            print(f"| `{prompt}` | " + " | ".join(cells) + " |")
        print()
        del engine
    print(f"Ollama runner crashes during this run (each retried after unloading): "
          f"{len(CRASHES)}" + (f" ({', '.join(CRASHES)})" if CRASHES else "") + ".\n")


def parse_pair(value):
    repo, separator, tag = value.partition("=")
    if not separator or not repo or not tag:
        raise argparse.ArgumentTypeError("expected REPO=OLLAMA_TAG")
    return repo, tag


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ollama", type=parse_pair, action="append", default=[],
                        metavar="REPO=TAG", help="Compare this Hugging Face model with an Ollama tag")
    parser.add_argument("--skip-onnx", action="store_true",
                        help="Run only the Ollama comparisons")
    parser.add_argument("--onnx-model", choices=list(ONNX_SHA256), default=MODEL,
                        help="Model whose fp32 ONNX export to compare (default: %(default)s)")
    args = parser.parse_args()
    if args.skip_onnx and not args.ollama:
        parser.error("--skip-onnx needs at least one --ollama pair")
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    print("# EXP-002 results: engine validation\n")
    generated = (f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC on {platform.system()} "
                 f"{platform.machine()}, Python {platform.python_version()}, numpy {np.__version__}.")
    if args.skip_onnx:
        print(f"{generated} ONNX comparison skipped.\n")
    else:
        engine = load_engine(args.onnx_model, PINNED[args.onnx_model])
        print(f"{generated} {engine.name} revision `{engine.revision}`, weights fingerprint "
              f"`{engine.fingerprint}`.\n")
        compare_onnx(engine, onnx_file(args.onnx_model))
        del engine
    if args.ollama:
        compare_ollama(args.ollama)


if __name__ == "__main__":
    main()
