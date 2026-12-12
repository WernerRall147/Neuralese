"""Speak and read neuralese: residual-vector packets, concept algebra, and injection.

* encode: text -> the residual vectors one layer writes for it (a packet).
* decode: packet -> readouts: logit lens (what each vector predicts next), nearest
  input embeddings (what it most resembles), and a Patchscopes-style verbalization
  (inject the vector into an identity prompt and let the model say what it is).
* compose: "king - man + woman" -> one vector built by arithmetic on concepts.
* inject: place any vector into a prompt and compare against an uninjected baseline.

Vectors are only meaningful for the exact weights and layer that produced them.
"""

import json
import math
import re

import numpy as np

from . import packet as packets
from . import transcript
from .engine import log_softmax
from .lens import LIMITATIONS, capture, layer_transcript, token_entry, top_tokens
from .packet import PacketMismatch

VERBALIZE_PREFIX = "cat -> cat\n1135 -> 1135\nhello -> hello\n"
VERBALIZE_SUFFIX = " ->"
PLACEHOLDER = "x"
MAX_TERMS = 16
MAX_COEFFICIENT = 1000.0
_TERM = re.compile(
    r'\s*(?:(?P<number>\d+(?:\.\d*)?|\.\d+)|(?P<op>[+\-*])|"(?P<quoted>[^"]{1,100})"'
    r'|(?P<word>[^\s+\-*"()]{1,100}))'
)


def _check_layer(engine, layer):
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer <= engine.n_layers:
        raise ValueError(f"layer must be between 0 and {engine.n_layers}")


def _placeholder_prompt(engine, prefix, suffix):
    before = engine.tokenizer.encode(prefix) if prefix else []
    marker = engine.tokenizer.encode(PLACEHOLDER, special=False)[-1:]
    after = engine.tokenizer.encode(suffix, special=False) if suffix else []
    return before + marker + after, len(before)


def verbalize(engine, vector, layer, max_new_tokens=6):
    """Identity-prompt Patchscope: the model continues 'cat -> cat ... <vector> ->'."""
    ids, position = _placeholder_prompt(engine, VERBALIZE_PREFIX, VERBALIZE_SUFFIX)
    steps = engine.generate(
        ids, max_new_tokens, patches={layer: {position: (np.asarray(vector, np.float32), "replace")}}
    )
    return "".join(step["token"] for step in steps).split("\n")[0].strip()


def readout(engine, vector, layer, top_k=5, verbal=True, exclude=()):
    vector = np.asarray(vector, dtype=np.float32)
    lens = log_softmax(engine.unembed(vector[None]))[0]
    cosine = engine.unit_embeddings() @ (vector / max(float(np.linalg.norm(vector)), 1e-12))
    if exclude:
        cosine = cosine.copy()
        cosine[list(exclude)] = -np.inf
    result = {
        "norm": float(np.linalg.norm(vector)),
        "logit_lens": [token_entry(engine, t, np.exp(lens[t])) for t in top_tokens(lens, top_k)],
        "nearest_tokens": [
            token_entry(engine, t, cosine[t], "cosine") for t in top_tokens(cosine, top_k)
        ],
    }
    if verbal:
        result["verbalization"] = verbalize(engine, vector, layer)
    return result


def _public(packet):
    return {key: value for key, value in packet.items() if key != "vectors"}


def chat_prompt(engine, prompt, system=None):
    """Wrap a prompt in ChatML (SmolLM2, Qwen); other templates need a raw prompt."""
    if engine.tokenizer.token_id("<|im_start|>") is None:
        raise ValueError("This tokenizer has no ChatML tokens; send a raw prompt instead")
    head = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return f"{head}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def talk(engine, prompt, *, max_new_tokens=32, temperature=0.0, seed=None, chat=False,
         system=None, top_logprobs=5, with_lens=False, lens_top_k=3):
    """Generate locally; return the reply's probability transcript (and layer transcript)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty text")
    text = chat_prompt(engine, prompt, system) if chat else prompt
    ids = engine.encode(text, limit=1024)
    steps = engine.generate(ids, max_new_tokens, temperature=temperature, seed=seed,
                            top_k=top_logprobs)
    result = transcript.analyze({
        "source_format": "local-engine",
        "model": engine.name,
        "request": {"prompt": prompt, "chat": chat, "system": system,
                    "max_new_tokens": max_new_tokens, "temperature": temperature, "seed": seed},
        "text": "".join(step["token"] for step in steps),
        "steps": steps,
    })
    if with_lens:
        result["layer_transcript"] = layer_transcript(
            engine, None, lens_top_k, ids=(ids + [step["id"] for step in steps])[-128:]
        )
    return result


def encode(engine, text, layer, dtype=None, note=None):
    _check_layer(engine, layer)
    ids, states = capture(engine, text)
    packet = packets.pack(
        states[layer], model=engine.name, fingerprint=engine.fingerprint, layer=layer,
        dtype=dtype, note=note,
    )
    original = states[layer].astype(np.float64)
    stored = np.asarray(packet["vectors"], dtype=np.float64)
    error = np.linalg.norm(stored - original, axis=-1) / np.maximum(
        np.linalg.norm(original, axis=-1), 1e-12
    )
    return {
        "packet": _public(packet),
        "compact": packets.to_compact(packet),
        "tokens": len(ids),
        "max_relative_quantization_error": float(error.max()),
    }


def decode(engine, packet, *, verbal=True, allow_mismatch=False, top_k=5):
    packet = packets.load(packet)
    if packet["dim"] != engine.d_model:
        raise PacketMismatch(
            f"Packet vectors have {packet['dim']} dimensions; {engine.name} uses {engine.d_model}"
        )
    _check_layer(engine, packet["layer"])
    if packet["fingerprint"] != engine.fingerprint and not allow_mismatch:
        raise PacketMismatch(
            f"Packet was written by {packet['model']} (fingerprint {packet['fingerprint']}); "
            f"the loaded model is {engine.name} ({engine.fingerprint}). Vectors from different "
            "weights are not comparable."
        )
    readouts = [
        readout(engine, vector, packet["layer"], top_k, verbal) for vector in packet["vectors"]
    ]
    return {
        "evidence": "packet_readout",
        "packet": {k: packet[k] for k in ("model", "fingerprint", "layer", "dtype", "count")},
        "fingerprint_match": packet["fingerprint"] == engine.fingerprint,
        "readings": {
            "identity": "".join(r["nearest_tokens"][0]["token"] for r in readouts),
            "prediction": "".join(r["logit_lens"][0]["token"] for r in readouts),
            "verbalized": [r.get("verbalization") for r in readouts] if verbal else None,
        },
        "vectors": readouts,
        "limitations": LIMITATIONS + [
            "Nearest-token and verbalized readings are lossy projections of continuous vectors.",
        ],
    }


def parse_expression(expression):
    """Parse ``[coef*]concept (+|-) [coef*]concept ...`` into (coefficient, phrase) terms."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 1000:
        raise ValueError("Expression must be nonempty text of at most 1000 characters")
    tokens, position = [], 0
    while position < len(expression):
        if expression[position:].strip() == "":
            break
        match = _TERM.match(expression, position)
        if not match or match.end() == position:
            raise ValueError(f"Cannot parse expression near {expression[position:position + 20]!r}")
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        position = match.end()
    terms, index = [], 0
    while index < len(tokens):
        sign = 1.0
        if tokens[index] in (("op", "+"), ("op", "-")):
            sign = -1.0 if tokens[index][1] == "-" else 1.0
            index += 1
        elif terms:
            raise ValueError("Use + or - between concepts")
        coefficient = 1.0
        if index < len(tokens) and tokens[index][0] == "number":
            coefficient = float(tokens[index][1])
            index += 1
            if index < len(tokens) and tokens[index] == ("op", "*"):
                index += 1
        if index >= len(tokens) or tokens[index][0] not in ("quoted", "word"):
            raise ValueError("Expected a concept (a word or a quoted phrase)")
        phrase = tokens[index][1].strip()
        index += 1
        if index + 1 < len(tokens) and tokens[index] == ("op", "*") and tokens[index + 1][0] == "number":
            coefficient *= float(tokens[index + 1][1])
            index += 2
        if not phrase:
            raise ValueError("Concepts must not be empty")
        if not math.isfinite(coefficient) or abs(coefficient) > MAX_COEFFICIENT:
            raise ValueError(f"Coefficients must be at most {MAX_COEFFICIENT:g} in magnitude")
        terms.append((sign * coefficient, phrase))
        if len(terms) > MAX_TERMS:
            raise ValueError(f"At most {MAX_TERMS} concepts are supported")
    if not terms:
        raise ValueError("Expression has no concepts")
    return terms


def concept_vector(engine, phrase, layer, context="The word{}"):
    """A concept's vector: mean token embedding at layer 0, else its last-token residual."""
    phrase_ids = engine.tokenizer.encode(" " + phrase, special=False)
    if not phrase_ids:
        raise ValueError(f"Concept {phrase!r} produced no tokens")
    if layer == 0:
        return engine.embed[phrase_ids].mean(axis=0), phrase_ids
    if context.count("{}") != 1:
        raise ValueError("context must contain exactly one {} placeholder")
    ids, states = capture(engine, context.replace("{}", " " + phrase, 1))
    return states[layer][-1], phrase_ids


def inject(engine, vector, layer, template, max_new_tokens=16):
    """Generate with ``vector`` replacing the residual at the template's {} position."""
    _check_layer(engine, layer)
    if not isinstance(template, str) or template.count("{}") != 1 or len(template) > 2000:
        raise ValueError("template must contain exactly one {} placeholder")
    prefix, suffix = template.split("{}")
    ids, position = _placeholder_prompt(engine, prefix, suffix)
    patch = {layer: {position: (np.asarray(vector, np.float32), "replace")}}
    injected = engine.generate(ids, max_new_tokens, patches=patch)
    baseline = engine.generate(ids, max_new_tokens)
    return {
        "template": template,
        "layer": layer,
        "with_vector": "".join(step["token"] for step in injected),
        "baseline_placeholder": PLACEHOLDER,
        "without_vector": "".join(step["token"] for step in baseline),
        "steps": injected,
    }


def compose(engine, expression, layer=0, *, into=None, top_k=8, max_new_tokens=16,
            context="The word{}", verbal=True):
    _check_layer(engine, layer)
    terms = parse_expression(expression)
    vector = np.zeros(engine.d_model, dtype=np.float32)
    used, described = set(), []
    for coefficient, phrase in terms:
        concept, ids = concept_vector(engine, phrase, layer, context)
        vector += coefficient * concept
        used.update(ids)
        described.append({
            "coefficient": coefficient, "phrase": phrase,
            "tokens": [engine.token_text(i) for i in ids],
        })
    result = {
        "evidence": "composed_vector",
        "model": engine.info(),
        "expression": expression,
        "layer": layer,
        "terms": described,
        "readout": readout(engine, vector, layer, top_k, verbal, exclude=used),
        "nearest_including_inputs": readout(engine, vector, layer, top_k, False)["nearest_tokens"],
        "limitations": [
            "Results exclude the input concepts by default, which flatters analogies "
            "(Nissim et al., 2020); the unfiltered neighbours are reported alongside.",
            "Composed vectors may fall off the model's natural activation manifold.",
        ],
    }
    if into:
        result["injection"] = inject(engine, vector, layer, into, max_new_tokens)
    return result


def _tokens(entries, key):
    return "  ".join(f"{json.dumps(e['token'], ensure_ascii=False)} {e[key]:.2f}" for e in entries)


def render_decode(result):
    packet = result["packet"]
    lines = [
        f"Neuralese packet: {packet['count']} vectors from {packet['model']} layer {packet['layer']}"
        f" ({packet['dtype']}); fingerprint {'matches' if result['fingerprint_match'] else 'MISMATCH'}",
        "",
        f"identity reading   (nearest input embedding): {json.dumps(result['readings']['identity'], ensure_ascii=False)}",
        f"prediction reading (logit lens, next token) : {json.dumps(result['readings']['prediction'], ensure_ascii=False)}",
    ]
    if result["readings"]["verbalized"] is not None:
        lines.append("verbalized by the model (identity patchscope): " + " | ".join(
            result["readings"]["verbalized"]))
    lines += ["", "  #    |v|  nearest tokens (cosine)              logit lens (p)"]
    for index, vector in enumerate(result["vectors"]):
        lines.append(f"{index:3d} {vector['norm']:6.1f}  {_tokens(vector['nearest_tokens'][:3], 'cosine'):<36} "
                     f"{_tokens(vector['logit_lens'][:3], 'p')}")
    return "\n".join(lines)


def render_compose(result):
    readout_ = result["readout"]
    terms = " ".join(f"{t['coefficient']:+g}*{json.dumps(t['phrase'], ensure_ascii=False)}"
                     for t in result["terms"])
    lines = [
        f"Composed vector at layer {result['layer']} of {result['model']['model']}: {terms}",
        f"nearest tokens, inputs excluded: {_tokens(readout_['nearest_tokens'], 'cosine')}",
        f"nearest tokens, all           : {_tokens(result['nearest_including_inputs'], 'cosine')}",
        f"logit lens                    : {_tokens(readout_['logit_lens'][:5], 'p')}",
    ]
    if "verbalization" in readout_:
        lines.append(f"verbalized by the model       : {json.dumps(readout_['verbalization'], ensure_ascii=False)}")
    if "injection" in result:
        injection = result["injection"]
        lines += [
            "",
            f"Injected into {json.dumps(injection['template'], ensure_ascii=False)} at layer {injection['layer']}:",
            f"  with vector      : {json.dumps(injection['with_vector'], ensure_ascii=False)}",
            f"  placeholder only : {json.dumps(injection['without_vector'], ensure_ascii=False)}",
        ]
    return "\n".join(lines)
