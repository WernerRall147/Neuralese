"""Command line for Neuralese Lab: ``python -m neuralese.lab <command>``.

API commands (fetch, parse) and ``dictionary list``/``show`` use only the standard library.
Local-model commands (lens, profile, talk, encode, decode, compose, verify, ``dictionary
add``/``verify``, serve with a model) need numpy and tokenizers: ``pip install -e ".[local]"``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from ..analysis import InvalidMessage, parse_json
from . import client, transcript
from .client import FetchError
from .weights import DEFAULT_MODEL, ModelError, cache_root

RECOMMENDED = [
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "llama", "135M", "0.27 GB", "default; verified against fp32 ONNX"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "llama", "360M", "0.72 GB", "stronger, still CPU-friendly"),
    ("Qwen/Qwen2.5-0.5B-Instruct", "qwen2", "494M", "0.99 GB", "multilingual"),
    ("Qwen/Qwen3-0.6B", "qwen3", "596M", "1.5 GB", "multilingual, q/k norms"),
]


def configure_threads():
    """Cap BLAS threads before numpy loads; oversubscription is very slow for small models."""
    count = str(min(8, max(1, (os.cpu_count() or 2) // 2)))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, count)


def _jsonable(value):
    return value.item() if hasattr(value, "item") else str(value)


def _emit(result, renderer, as_json):
    if as_json:
        # ASCII-only JSON survives redirection under any console encoding (e.g. cp1252 on
        # Windows), so saved output can be parsed or uploaded to the website unchanged.
        print(json.dumps(result, indent=2, ensure_ascii=True, default=_jsonable))
    else:
        print(renderer(result))


def _progress(name, done, total):
    if total:
        print(f"\rdownloading {name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="",
              file=sys.stderr, flush=True)
        if done >= total:
            print(file=sys.stderr)


def load_engine(model=DEFAULT_MODEL, revision="main", offline=False):
    configure_threads()
    try:
        from .engine import Engine
    except ImportError as exc:
        raise ModelError('Local models need the optional extra: pip install -e ".[local]"') from exc
    return Engine.load(model, revision, offline=offline, progress=_progress)


def _engine(args):
    return load_engine(args.model, args.revision, args.offline)


def _read_input(value):
    if value == "-":
        return sys.stdin.read()
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8")
    return value


def cmd_fetch(args):
    style = args.style
    path, body = client.build_request(
        style, args.model, args.prompt, system=args.system, top_logprobs=args.top_logprobs,
        max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
    )
    key = None
    if args.api_key_env:
        key = client.clean_api_key(os.environ.get(args.api_key_env),
                                   f"Environment variable {args.api_key_env}")
    envelope = client.fetch(
        args.base_url or client.DEFAULT_BASE_URLS[style], style, path, body,
        api_key=key, key_header=args.key_header, timeout=args.timeout,
    )
    if args.save:
        Path(args.save).write_text(json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved raw evidence to {args.save}", file=sys.stderr)
    _emit(transcript.analyze(transcript.normalize(envelope)), transcript.render, args.json)


def cmd_parse(args):
    raw = sys.stdin.buffer.read() if args.file == "-" else Path(args.file).read_bytes()
    _emit(transcript.analyze(transcript.normalize(parse_json(raw))), transcript.render, args.json)


def cmd_lens(args):
    from . import lens
    result = lens.layer_transcript(_engine(args), _read_input(args.text), args.top_k)
    _emit(result, lambda r: lens.render_transcript(r, args.positions, args.stride), args.json)


def cmd_profile(args):
    from . import lens
    _emit(lens.layer_profile(_engine(args), _read_input(args.text)), lens.render_profile, args.json)


def cmd_talk(args):
    from . import communicate, lens
    result = communicate.talk(
        _engine(args), _read_input(args.prompt), max_new_tokens=args.max_tokens,
        temperature=args.temperature, seed=args.seed, chat=args.chat, system=args.system,
        with_lens=args.lens,
    )

    def render(r):
        text = transcript.render(r)
        if "layer_transcript" in r:
            text += "\n\n" + lens.render_transcript(r["layer_transcript"], args.positions, args.stride)
        return text

    _emit(result, render, args.json)


def cmd_encode(args):
    from . import communicate
    engine = _engine(args)
    layer = args.layer if args.layer is not None else round(engine.n_layers / 6)
    result = communicate.encode(engine, _read_input(args.text), layer, args.dtype, args.note)
    if args.out:
        content = json.dumps(result["packet"]) if args.json else result["compact"]
        Path(args.out).write_text(content, encoding="utf-8")
    print(
        f"{result['tokens']} vectors from layer {layer} of {engine.name}; "
        f"max relative quantization error {result['max_relative_quantization_error']:.1e}",
        file=sys.stderr,
    )
    if not args.out:
        print(json.dumps(result["packet"]) if args.json else result["compact"])


def cmd_decode(args):
    from . import communicate
    result = communicate.decode(
        _engine(args), _read_input(args.packet).strip(), verbal=not args.no_verbalize,
        allow_mismatch=args.allow_mismatch, top_k=args.top_k,
    )
    _emit(result, communicate.render_decode, args.json)


def cmd_compose(args):
    from . import communicate
    result = communicate.compose(
        _engine(args), args.expression, args.layer, into=args.into, top_k=args.top_k,
        max_new_tokens=args.max_tokens, context=args.context, verbal=not args.no_verbalize,
    )
    _emit(result, communicate.render_compose, args.json)


def cmd_dictionary(args):
    from . import dictionary
    path = Path(args.file)
    if not path.is_file():
        raise ValueError(f"No dictionary at {path}: run from the repository root or pass --file")
    document = dictionary.load(path)
    if args.action == "list":
        entries = dictionary.find(document, layer=args.layer, status=args.status)
        _emit({**document, "entries": entries}, lambda d: dictionary.render_list(document, entries), args.json)
        return
    if args.action == "show":
        entries = dictionary.find(document, word=args.word, layer=args.layer)
        if not entries:
            known = sorted({entry["word"] for entry in document["entries"]})
            raise ValueError(f"{args.word!r} is not in the dictionary" + (f" at layer {args.layer}" if
                             args.layer is not None else "") + ". Words: " + ", ".join(known))
        _emit(entries, lambda found: "\n\n".join(
            dictionary.render_entry(document, entry, not args.no_packet) for entry in found), args.json)
        return
    model = document["model"]
    engine = load_engine(model["model"], model["revision"] or "main", args.offline)
    if args.action == "say":
        entries = dictionary.find(document, word=args.word, layer=args.layer)
        if not entries:
            raise ValueError(f"{args.word!r} is not in the dictionary"
                             + (f" at layer {args.layer}" if args.layer is not None else ""))
        if len(entries) > 1:
            layers = ", ".join(str(entry["layer"]) for entry in entries)
            raise ValueError(f"{args.word!r} has entries at layers {layers}; choose one with --layer")
        result = dictionary.say(engine, document, entries[0], args.into, args.max_tokens)
        _emit(result, dictionary.render_say, args.json)
        return
    if args.action == "add":
        targets = [target.strip() for target in args.targets.split(",") if target.strip()]
        contributor = {"name": args.contributor, "kind": args.kind}
        contributor.update({key: value for key, value in (("operator", args.operator),
                                                          ("source", args.source)) if value})
        print(f"Building {args.word!r} at layer {args.layer}: measuring decoding references for "
              f"{len(document['protocol']['vocabulary']) + 1} words, then the evidence. This takes "
              "a few minutes on a laptop CPU.", file=sys.stderr)
        entry = dictionary.build_entry(engine, document, args.word, args.layer, gloss=args.gloss,
                                       targets=targets, contributor=contributor)
        dictionary.save(dictionary.add(document, entry), path)
        print(f"Saved {entry['word']!r} at layer {entry['layer']} ({entry['status']}) to {path}",
              file=sys.stderr)
        _emit(entry, lambda e: dictionary.render_entry(document, e), args.json)
        return
    entries = dictionary.find(document, word=args.word, layer=args.layer)
    if not entries:
        raise ValueError("No entries match")
    print(f"Verifying {len(entries)} entries: measuring decoding references first.", file=sys.stderr)
    prepared = dictionary.prepare(engine, document, [entry["word"] for entry in entries])
    results = [dictionary.verify_entry(engine, document, entry, prepared) for entry in entries]
    _emit(results, dictionary.render_verify, args.json)
    if not all(result["agrees"] for result in results):
        raise ValueError("Some entries did not reproduce")


def cmd_verify(args):
    from . import verify
    result = verify.against_ollama(_engine(args), args.ollama_model, args.ollama_url)
    _emit(result, verify.render, args.json)
    if not result["consistent"]:
        raise ValueError("The engine and the reference runtime disagree")


def cmd_models(args):
    print("Recommended small models (public, safetensors, CPU-friendly):")
    for row in RECOMMENDED:
        print("  {:<38} {:<6} {:>5} {:>8}  {}".format(*row))
    root = cache_root() / "models"
    cached = sorted(root.glob("*/snapshots/*/manifest.json")) if root.is_dir() else []
    print(f"\nCached in {root}:" if cached else f"\nNothing cached yet in {root}.")
    for manifest in cached:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        size = sum(entry["size"] for entry in data["files"].values())
        print(f"  {data['repo']}@{data['commit'][:12]}  {size / 1e9:.2f} GB")


def cmd_serve(args):
    from .server import run
    run(args)


def _local_options(parser):
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Hugging Face repo (org/name) or local directory (default: %(default)s)")
    parser.add_argument("--revision", default="main", help="Branch, tag or commit to pin")
    parser.add_argument("--offline", action="store_true", help="Use only the local cache")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="neuralese-lab",
        description="Capture, transcribe and communicate with model representations.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="Ask an OpenAI-compatible/Ollama endpoint; show its logprob transcript")
    fetch.add_argument("prompt")
    fetch.add_argument("--model", default=client.DEFAULT_MODEL, help="Upstream model (default: %(default)s)")
    fetch.add_argument("--style", choices=client.STYLES, default="openai-chat",
                       help="openai-chat (any OpenAI-compatible server) or ollama-generate (raw prompt)")
    fetch.add_argument("--base-url", help="Default: local Ollama for the chosen style")
    fetch.add_argument("--system")
    fetch.add_argument("--top-logprobs", type=int, default=5)
    fetch.add_argument("--max-tokens", type=int, default=64)
    fetch.add_argument("--temperature", type=float, default=0.0)
    fetch.add_argument("--seed", type=int)
    fetch.add_argument("--api-key-env", help="Name of the environment variable holding an API key")
    fetch.add_argument("--key-header", choices=("authorization", "api-key"), default="authorization",
                       help="api-key for Azure OpenAI key authentication")
    fetch.add_argument("--timeout", type=float, default=120.0)
    fetch.add_argument("--save", help="Write the raw response evidence to this JSON file")
    fetch.add_argument("--json", action="store_true")
    fetch.set_defaults(handler=cmd_fetch)

    parse = commands.add_parser("parse", help="Transcribe a saved OpenAI/Ollama response with logprobs")
    parse.add_argument("file", help="JSON file, or - for stdin")
    parse.add_argument("--json", action="store_true")
    parse.set_defaults(handler=cmd_parse)

    for name, handler, helptext in (
        ("lens", cmd_lens, "Layer transcript: what every layer would predict (logit lens)"),
        ("profile", cmd_profile, "Per-layer measurements of what the residual stream encodes"),
    ):
        command = commands.add_parser(name, help=helptext)
        command.add_argument("text", help="Text, @file, or - for stdin")
        _local_options(command)
        if name == "lens":
            command.add_argument("--top-k", type=int, default=3)
        command.add_argument("--positions", type=int, default=8, help="Columns to show (last N tokens)")
        command.add_argument("--stride", type=int, default=1, help="Show every Nth layer")
        command.set_defaults(handler=handler)

    talk = commands.add_parser("talk", help="Talk to the local model and see the neuralese of its reply")
    talk.add_argument("prompt", help="Prompt, @file, or - for stdin")
    _local_options(talk)
    talk.add_argument("--chat", action="store_true", help="Wrap the prompt in the ChatML template")
    talk.add_argument("--system")
    talk.add_argument("--max-tokens", type=int, default=32)
    talk.add_argument("--temperature", type=float, default=0.0)
    talk.add_argument("--seed", type=int)
    talk.add_argument("--lens", action="store_true", help="Also show the layer transcript")
    talk.add_argument("--positions", type=int, default=8)
    talk.add_argument("--stride", type=int, default=3)
    talk.set_defaults(handler=cmd_talk)

    encode = commands.add_parser("encode", help="Write text as a neuralese packet (residual vectors)")
    encode.add_argument("text", help="Text, @file, or - for stdin")
    _local_options(encode)
    encode.add_argument("--layer", type=int, help="Residual layer (default: about 1/6 of the depth)")
    encode.add_argument("--dtype", choices=("float16", "float32"))
    encode.add_argument("--note")
    encode.add_argument("--out", help="Write the packet to a file instead of stdout")
    encode.set_defaults(handler=cmd_encode)

    decode = commands.add_parser("decode", help="Read a neuralese packet back into human-readable form")
    decode.add_argument("packet", help="Compact NL1: string, JSON, @file, or - for stdin")
    _local_options(decode)
    decode.add_argument("--top-k", type=int, default=5)
    decode.add_argument("--no-verbalize", action="store_true", help="Skip the patchscope verbalization")
    decode.add_argument("--allow-mismatch", action="store_true",
                        help="Decode even if the packet came from different weights")
    decode.set_defaults(handler=cmd_decode)

    compose = commands.add_parser("compose", help='Speak neuralese: concept algebra such as "king - man + woman"')
    compose.add_argument("expression")
    _local_options(compose)
    compose.add_argument("--layer", type=int, default=0, help="0 = input embeddings (default)")
    compose.add_argument("--into", help='Inject into a prompt template containing {}, e.g. "I flew to {} and"')
    compose.add_argument("--context", default="The word{}", help="Template used for concepts at layers > 0")
    compose.add_argument("--top-k", type=int, default=8)
    compose.add_argument("--max-tokens", type=int, default=16)
    compose.add_argument("--no-verbalize", action="store_true")
    compose.set_defaults(handler=cmd_compose)

    words = commands.add_parser(
        "dictionary", help="The Neuralese Dictionary: look up, add and verify neuralese words")
    actions = words.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", help="List entries with their evidence")
    listing.add_argument("--layer", type=int)
    listing.add_argument("--status", choices=("validated", "partial", "failed"))
    show = actions.add_parser("show", help="Show one word's entries, evidence and packets")
    show.add_argument("word")
    show.add_argument("--layer", type=int)
    show.add_argument("--no-packet", action="store_true", help="Leave out the NL1: packet")
    say = actions.add_parser("say", help="Speak a word: inject its vector into your sentence (local model)")
    say.add_argument("word")
    say.add_argument("--into", required=True, help='A sentence with a " {}" slot, e.g. "I swam in the {} and"')
    say.add_argument("--layer", type=int)
    say.add_argument("--max-tokens", type=int, default=16)
    add = actions.add_parser("add", help="Build a new entry and measure its evidence (local model)")
    add.add_argument("word", help="A word that is a single token for the model")
    add.add_argument("--layer", type=int, required=True)
    add.add_argument("--targets", required=True,
                     help="Comma-separated words the meaning predicts, written before you see results")
    add.add_argument("--gloss", required=True, help="What the word means, in a few words")
    add.add_argument("--contributor", required=True, help="Your name or handle")
    add.add_argument("--kind", choices=("human", "agent"), required=True)
    add.add_argument("--operator", help="For agents: the person operating the agent")
    add.add_argument("--source", help="Where the entry comes from, e.g. an issue or experiment")
    check = actions.add_parser("verify", help="Rebuild entries and check that their evidence reproduces")
    check.add_argument("word", nargs="?")
    check.add_argument("--layer", type=int)
    for action in (listing, show, say, add, check):
        action.add_argument("--file", default=str(Path("dictionary") / "smollm2-135m.json"),
                            help="Dictionary file (default: %(default)s)")
        action.add_argument("--json", action="store_true")
    for action in (say, add, check):
        action.add_argument("--offline", action="store_true", help="Use only the local model cache")
    words.set_defaults(handler=cmd_dictionary)

    models = commands.add_parser("models", help="List recommended and cached local models")
    models.set_defaults(handler=cmd_models)

    verify = commands.add_parser(
        "verify", help="Cross-check the local engine against Ollama serving the same weights")
    _local_options(verify)
    verify.add_argument("--ollama-model", default=client.DEFAULT_MODEL,
                        help="Ollama tag holding the same weights (default: %(default)s)")
    verify.add_argument("--ollama-url", default=client.DEFAULT_BASE_URLS["ollama-generate"])
    verify.set_defaults(handler=cmd_verify)

    serve = commands.add_parser("serve", help="Run the loopback lab API and web UI")
    serve.add_argument("--port", type=int, default=8766)
    serve.add_argument("--host", default="127.0.0.1",
                       help="Bind address; use 0.0.0.0 only inside a container")
    serve.add_argument("--allow-host", action="append", default=[],
                       help="Extra Host header value to accept, e.g. 127.0.0.1:18766")
    serve.add_argument("--model", default=DEFAULT_MODEL, help="Local model to load (default: %(default)s)")
    serve.add_argument("--revision", default="main")
    serve.add_argument("--offline", action="store_true")
    serve.add_argument("--no-local", action="store_true", help="Do not load a local model (API mode only)")
    serve.add_argument("--upstream", help="OpenAI-compatible base URL for fetch (default: local Ollama)")
    serve.add_argument("--upstream-style", choices=client.STYLES, default="openai-chat")
    serve.add_argument("--upstream-model", default=client.DEFAULT_MODEL)
    serve.add_argument("--api-key-env", help="Environment variable holding the upstream API key")
    serve.add_argument("--key-header", choices=("authorization", "api-key"), default="authorization")
    serve.set_defaults(handler=cmd_serve)
    return parser


def main(argv=None):
    configure_threads()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    args = build_parser().parse_args(argv)
    try:
        args.handler(args)
    except (InvalidMessage, ValueError, FetchError, ModelError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
