"""The Neuralese Dictionary: neuralese words, each with evidence that it means what it says.

A dictionary file holds entries for one model. An entry is the vector for one headword at
one layer, stored as a neuralese packet, with a gloss, the target words its meaning
predicts, and behavioural evidence (see behaviour.py):

* does the vector raise its target words more than random vectors of the same norm?
* does it raise them more than it raises any other entry's target words?
* how close does its behaviour come to writing the word itself?

Reading and validating a dictionary needs only the standard library. Building and
verifying entries needs the local model: pip install -e ".[local]".
"""

import json
import math
import re
import zlib
from pathlib import Path

from ..analysis import InvalidMessage, parse_json
from . import packet as packets

FORMAT = "neuralese-dictionary/1"
PROTOCOL = "context-mean/1"
STATUSES = ("validated", "partial", "failed")
CONTRIBUTOR_KINDS = ("agent", "human")
DEFAULT_PATH = Path("dictionary") / "smollm2-135m.json"
MAX_BYTES = 16 << 20
MAX_ENTRIES = 10_000
DIGITS = 4
WORD = re.compile(r"[A-Za-z][A-Za-z'-]{0,39}")
EVIDENCE = ("lift_bits", "written_lift_bits", "z", "beats_all_controls", "controls", "fidelity",
            "specificity_rank", "competitors", "most_lifted", "decoded_as", "decoded_rank",
            "nearest_tokens", "verbalized")
CONTROLS = ("count", "seed", "lift_mean_bits", "lift_sd_bits", "lift_max_bits", "fidelity_mean")


class DictionaryError(InvalidMessage):
    pass


def status_for(evidence, z_threshold):
    """validated: steers (beats every random control, z >= threshold) and is specific (raises
    its own targets most); partial: steers but another meaning rises more; failed otherwise."""
    z = evidence["z"]
    if z is None or z < z_threshold or not evidence["beats_all_controls"]:
        return "failed"
    return "validated" if evidence["specificity_rank"] == 1 else "partial"


def control_seed(seed, word, layer):
    """Each entry's random controls get their own reproducible seed."""
    return seed + zlib.crc32(f"{word}/{layer}".encode())


# ------------------------------------------------------------------------- validation

def _fail(where, problem):
    raise DictionaryError(f"{where} {problem}")


def _keys(value, where, required, optional=()):
    if not isinstance(value, dict):
        _fail(where, "must be an object")
    missing = [key for key in required if key not in value]
    unknown = sorted(set(value) - set(required) - set(optional))
    if missing:
        _fail(where, "is missing " + ", ".join(missing))
    if unknown:
        _fail(where, "has unknown fields: " + ", ".join(unknown))


def _text(value, where, limit, nullable=False):
    if value is None and nullable:
        return
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        _fail(where, f"must be nonempty text of at most {limit} characters")


def _word(value, where):
    if not isinstance(value, str) or not WORD.fullmatch(value):
        _fail(where, "must be a word: a letter followed by up to 39 letters, hyphens or apostrophes")


def _integer(value, where, low, high, nullable=False):
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        _fail(where, f"must be an integer from {low} to {high}")


def _number(value, where, nullable=False):
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(where, "must be a finite number")


def _list(value, where, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        _fail(where, f"must be a list of {low} to {high} items")
    return value


def _template(value, where):
    _text(value, where, 2000)
    if value.count("{}") != 1 or " {}" not in value or not value.split(" {}")[0].strip():
        _fail(where, "needs exactly one {} slot, after a space and some text")


def _validate_model(model):
    _keys(model, "model", ("model", "revision", "fingerprint"))
    _text(model["model"], "model.model", 200)
    _text(model["revision"], "model.revision", 100, nullable=True)
    if not isinstance(model["fingerprint"], str) or not re.fullmatch(r"[0-9a-f]{64}", model["fingerprint"]):
        _fail("model.fingerprint", "must be a SHA-256 hex digest")


def _validate_protocol(protocol):
    _keys(protocol, "protocol", ("name", "carriers", "templates", "placeholder", "controls", "seed",
                                 "z_threshold", "vocabulary"))
    if protocol["name"] != PROTOCOL:
        _fail("protocol.name", f"must be {PROTOCOL}")
    for index, carrier in enumerate(_list(protocol["carriers"], "protocol.carriers", 1, 64)):
        _text(carrier, f"protocol.carriers[{index}]", 200)
    for index, template in enumerate(_list(protocol["templates"], "protocol.templates", 1, 100)):
        _template(template, f"protocol.templates[{index}]")
    _text(protocol["placeholder"], "protocol.placeholder", 20)
    _integer(protocol["controls"], "protocol.controls", 2, 1000)
    _integer(protocol["seed"], "protocol.seed", 0, 2**31 - 1)
    _number(protocol["z_threshold"], "protocol.z_threshold")
    vocabulary = _list(protocol["vocabulary"], "protocol.vocabulary", 0, 1000)
    for index, word in enumerate(vocabulary):
        _word(word, f"protocol.vocabulary[{index}]")
    if len(set(vocabulary)) != len(vocabulary):
        _fail("protocol.vocabulary", "has duplicate words")


def _validate_evidence(evidence, where):
    _keys(evidence, where, EVIDENCE)
    for key in ("lift_bits", "written_lift_bits", "fidelity"):
        _number(evidence[key], f"{where}.{key}")
    _number(evidence["z"], f"{where}.z", nullable=True)
    if not isinstance(evidence["beats_all_controls"], bool):
        _fail(f"{where}.beats_all_controls", "must be true or false")
    controls = evidence["controls"]
    _keys(controls, f"{where}.controls", CONTROLS)
    _integer(controls["count"], f"{where}.controls.count", 2, 1000)
    _integer(controls["seed"], f"{where}.controls.seed", 0, 2**40)
    for key in CONTROLS[2:]:
        _number(controls[key], f"{where}.controls.{key}")
    _integer(evidence["specificity_rank"], f"{where}.specificity_rank", 1, MAX_ENTRIES, nullable=True)
    _integer(evidence["competitors"], f"{where}.competitors", 0, MAX_ENTRIES, nullable=True)
    if evidence["most_lifted"] is not None:
        _word(evidence["most_lifted"], f"{where}.most_lifted")
    for index, item in enumerate(_list(evidence["decoded_as"], f"{where}.decoded_as", 0, 10)):
        _keys(item, f"{where}.decoded_as[{index}]", ("word", "kl_bits"))
        _word(item["word"], f"{where}.decoded_as[{index}].word")
        _number(item["kl_bits"], f"{where}.decoded_as[{index}].kl_bits")
    _integer(evidence["decoded_rank"], f"{where}.decoded_rank", 1, 1001, nullable=True)
    for index, token in enumerate(_list(evidence["nearest_tokens"], f"{where}.nearest_tokens", 0, 10)):
        if not isinstance(token, str) or len(token) > 100:
            _fail(f"{where}.nearest_tokens[{index}]", "must be text")
    if evidence["verbalized"] is not None and (not isinstance(evidence["verbalized"], str)
                                               or len(evidence["verbalized"]) > 200):
        _fail(f"{where}.verbalized", "must be text of at most 200 characters or null")


def _validate_entry(entry, where, document):
    _keys(entry, where, ("word", "layer", "gloss", "targets", "status", "evidence", "packet",
                         "contributor"))
    _word(entry["word"], f"{where}.word")
    _integer(entry["layer"], f"{where}.layer", 0, 1000)
    _text(entry["gloss"], f"{where}.gloss", 300)
    targets = _list(entry["targets"], f"{where}.targets", 1, 32)
    for index, target in enumerate(targets):
        _word(target, f"{where}.targets[{index}]")
    if len(set(targets)) != len(targets):
        _fail(f"{where}.targets", "has duplicate words")
    _validate_evidence(entry["evidence"], f"{where}.evidence")
    expected = status_for(entry["evidence"], document["protocol"]["z_threshold"])
    if entry["status"] != expected:
        _fail(f"{where}.status", f"is {entry['status']!r}, but its evidence says {expected!r}")
    contributor = entry["contributor"]
    _keys(contributor, f"{where}.contributor", ("name", "kind"), ("operator", "source"))
    _text(contributor["name"], f"{where}.contributor.name", 100)
    if contributor["kind"] not in CONTRIBUTOR_KINDS:
        _fail(f"{where}.contributor.kind", "must be agent or human")
    for key in ("operator", "source"):
        if key in contributor:
            _text(contributor[key], f"{where}.contributor.{key}", 200)
    if not isinstance(entry["packet"], str) or not entry["packet"].startswith(packets.PREFIX):
        _fail(f"{where}.packet", f"must be a compact {packets.PREFIX} packet")
    try:
        packet = packets.load(entry["packet"])
    except InvalidMessage as exc:
        raise DictionaryError(f"{where}.packet is invalid: {exc}") from None
    model = document["model"]
    if packet["count"] != 1 or packet["layer"] != entry["layer"] or packet["model"] != model["model"] \
            or packet["fingerprint"] != model["fingerprint"]:
        _fail(f"{where}.packet", "must hold one vector from this dictionary's model at the entry's layer")
    return packet["dim"]


def validate(document):
    """Check a dictionary strictly; return it unchanged. Raises DictionaryError."""
    _keys(document, "dictionary", ("format", "title", "model", "protocol", "entries"), ("description",))
    if document["format"] != FORMAT:
        _fail("format", f"must be {FORMAT}")
    _text(document["title"], "title", 200)
    if "description" in document:
        _text(document["description"], "description", 2000)
    _validate_model(document["model"])
    _validate_protocol(document["protocol"])
    seen, dims = set(), set()
    for index, entry in enumerate(_list(document["entries"], "entries", 0, MAX_ENTRIES)):
        dims.add(_validate_entry(entry, f"entries[{index}]", document))
        key = (entry["word"], entry["layer"])
        if key in seen:
            _fail(f"entries[{index}]", f"repeats {entry['word']!r} at layer {entry['layer']}")
        seen.add(key)
    if len(dims) > 1:
        _fail("entries", "hold vectors of different sizes")
    return document


def load(path):
    """Read and validate a dictionary file."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise DictionaryError(f"{path} is larger than {MAX_BYTES >> 20} MiB")
    return validate(parse_json(path.read_bytes()))


def dumps(document):
    return json.dumps(validate(document), indent=2, ensure_ascii=False) + "\n"


def save(document, path):
    Path(path).write_text(dumps(document), encoding="utf-8", newline="\n")


def find(document, word=None, layer=None, status=None):
    return [entry for entry in document["entries"]
            if (word is None or entry["word"].lower() == word.lower())
            and (layer is None or entry["layer"] == layer)
            and (status is None or entry["status"] == status)]


def vector(entry):
    """The entry's vector as a list of floats."""
    return packets.load(entry["packet"])["vectors"][0]


# ------------------------------------------------------------------- building (local)

def _rounded(value):
    if isinstance(value, float):
        return round(value, DIGITS)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return value


def prepare(engine, document, words=()):
    """Templates and a decoding vocabulary for ``document``'s protocol, built once and shared
    by every entry that is built or verified. ``words`` join the decoding candidates."""
    from . import behaviour

    if engine.fingerprint != document["model"]["fingerprint"]:
        raise DictionaryError(
            f"The loaded model ({engine.name}, fingerprint {engine.fingerprint}) is not the "
            f"dictionary's ({document['model']['model']}, {document['model']['fingerprint']})")
    protocol = document["protocol"]
    templates = behaviour.Templates(engine, protocol["templates"], protocol["placeholder"])
    candidates = list(dict.fromkeys([*protocol["vocabulary"], *words]))
    return templates, behaviour.Vocabulary.compute(templates, candidates)


def build_entry(engine, document, word, layer, *, gloss, targets, contributor, prepared=None,
                competitors=None):
    """Build an entry with the dictionary's protocol and measure its evidence.

    The evidence is measured on the vector exactly as published in the packet. Specificity
    compares the entry's target words with ``competitors`` ({word: target words}); by default,
    those of every other entry at the same layer."""
    import numpy as np

    from . import behaviour

    _word(word, "word")
    _text(gloss, "gloss", 300)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Give one or more different target words")
    for target in targets:
        _word(target, "target word")
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer <= engine.n_layers:
        raise ValueError(f"layer must be between 0 and {engine.n_layers}")
    protocol = document["protocol"]
    # Cheap checks first: building the decoding references takes minutes.
    token = behaviour.single_token(engine, word)
    target_ids = [behaviour.single_token(engine, target, "target word") for target in targets]
    if competitors is None:
        competitors = {entry["word"]: entry["targets"] for entry in find(document, layer=layer)}
    others = {other: [behaviour.single_token(engine, t, "target word") for t in words]
              for other, words in competitors.items() if other != word}
    others[word] = target_ids
    templates, vocabulary = prepared or prepare(engine, document, [word])
    if word not in vocabulary.words:
        raise ValueError(f"{word!r} is not among the decoding candidates")
    if token == templates.placeholder:
        raise ValueError("The word must differ from the placeholder")
    states = behaviour.context_states(engine, token, protocol["carriers"])
    model = document["model"]
    packet = packets.pack([states[layer]], model=model["model"], fingerprint=model["fingerprint"],
                          layer=layer, note=f"{word}: neuralese dictionary entry ({PROTOCOL})")
    published = np.asarray(packet["vectors"][0], dtype=np.float32)
    evidence = _rounded(behaviour.evaluate(
        templates, published, layer, token, target_ids, controls=protocol["controls"],
        seed=control_seed(protocol["seed"], word, layer), word=word, others=others,
        vocabulary=vocabulary))
    return {
        "word": word, "layer": layer, "gloss": gloss, "targets": list(targets),
        "status": status_for(evidence, protocol["z_threshold"]), "evidence": evidence,
        "packet": packets.to_compact(packet), "contributor": dict(contributor),
    }


def add(document, entry):
    """Insert or replace (same word and layer) an entry; keep entries sorted."""
    entries = [e for e in document["entries"] if (e["word"], e["layer"]) != (entry["word"], entry["layer"])]
    entries.append(entry)
    entries.sort(key=lambda e: (e["layer"], e["word"].lower()))
    return validate({**document, "entries": entries})


def say(engine, document, entry, template, max_new_tokens=16):
    """Speak an entry: inject its vector into ``template``'s ' {}' slot and continue the text.

    Returns three continuations: with the vector, with the placeholder (no information),
    and with the headword written in the slot (what the vector aims to mean)."""
    import numpy as np

    from . import behaviour

    if engine.fingerprint != document["model"]["fingerprint"]:
        raise DictionaryError("The loaded model is not this dictionary's model")
    prefix, suffix = behaviour.split_template(template)
    before = engine.encode(prefix)
    after = engine.tokenizer.encode(suffix, special=False) if suffix else []
    placeholder = behaviour.single_token(engine, document["protocol"]["placeholder"], "placeholder")
    patch = {entry["layer"]: {len(before): (np.asarray(vector(entry), dtype=np.float32), "replace")}}

    def text(ids, patches=None):
        return "".join(step["token"] for step in engine.generate(ids, max_new_tokens, patches=patches))

    return {
        "word": entry["word"], "layer": entry["layer"], "status": entry["status"], "template": template,
        "with_vector": text(before + [placeholder] + after, patch),
        "placeholder_only": text(before + [placeholder] + after),
        "written_word": text(before + [behaviour.single_token(engine, entry["word"])] + after),
    }


def verify_entry(engine, document, entry, prepared):
    """Rebuild an entry from the protocol and compare it with what the dictionary records."""
    import numpy as np

    rebuilt = build_entry(engine, document, entry["word"], entry["layer"], gloss=entry["gloss"],
                          targets=entry["targets"], contributor=entry["contributor"], prepared=prepared)
    old, new = np.asarray(vector(entry)), np.asarray(vector(rebuilt))
    ev_old, ev_new = entry["evidence"], rebuilt["evidence"]
    checks = {
        "vector": float(np.max(np.abs(old - new)) / max(float(np.max(np.abs(old))), 1e-12)) < 1e-3,
        "status": entry["status"] == rebuilt["status"],
        "lift_bits": math.isclose(ev_old["lift_bits"], ev_new["lift_bits"], abs_tol=0.01),
        "fidelity": math.isclose(ev_old["fidelity"], ev_new["fidelity"], abs_tol=0.01),
        "decoded_as": [d["word"] for d in ev_old["decoded_as"][:1]] == [d["word"] for d in ev_new["decoded_as"][:1]],
        "verbalized": ev_old["verbalized"] == ev_new["verbalized"],
    }
    if ev_old["competitors"] != ev_new["competitors"]:
        checks.pop("status")  # The dictionary has grown since; specificity is measured anew.
    return {"word": entry["word"], "layer": entry["layer"], "agrees": all(checks.values()),
            "checks": checks, "recorded": ev_old, "measured": ev_new, "status": rebuilt["status"]}


# ------------------------------------------------------------------------- rendering

def _z(value):
    return "     –" if value is None else f"{value:6.1f}"


def render_list(document, entries):
    model = document["model"]
    revision = (model["revision"] or "unpinned")[:8]
    lines = [f"{document['title']} ({model['model']} @ {revision}): {len(entries)} of "
             f"{len(document['entries'])} entries", "",
             f"{'word':<12} {'layer':>5}  {'status':<9}  {'lift':>6}  {'z':>6}  {'fidelity':>8}  "
             f"{'behaves like':<12}  verbalized"]
    for entry in entries:
        evidence = entry["evidence"]
        decoded = evidence["decoded_as"][0]["word"] if evidence["decoded_as"] else "–"
        lines.append(f"{entry['word']:<12} {entry['layer']:>5}  {entry['status']:<9}  "
                     f"{evidence['lift_bits']:+6.2f}  {_z(evidence['z'])}  {evidence['fidelity']:8.2f}  "
                     f"{decoded:<12}  {json.dumps(evidence['verbalized'], ensure_ascii=False)}")
    lines += ["", "lift: bits the target words gain when the vector replaces a placeholder. z: the lift "
              "against random vectors of the same norm. fidelity: 1 = behaves like the written word, "
              "0 = like the placeholder. behaves like: the closest written word, by behaviour."]
    return "\n".join(lines)


def render_entry(document, entry, with_packet=True):
    evidence, controls = entry["evidence"], entry["evidence"]["controls"]
    decoded = ", ".join(f"{d['word']} ({d['kl_bits']:.2f} bits)" for d in evidence["decoded_as"]) or "–"
    lines = [
        f"{entry['word']} · layer {entry['layer']} of {document['model']['model']} · {entry['status']}",
        f"gloss: {entry['gloss']}",
        f"target words: {', '.join(entry['targets'])}",
        "",
        f"steering lift          {evidence['lift_bits']:+.2f} bits on the target words "
        f"(writing the word: {evidence['written_lift_bits']:+.2f})",
        f"random controls        {controls['count']} vectors of the same norm: mean "
        f"{controls['lift_mean_bits']:+.2f}, sd {controls['lift_sd_bits']:.2f}, max "
        f"{controls['lift_max_bits']:+.2f} bits; z = {_z(evidence['z']).strip()}, "
        f"{'beats' if evidence['beats_all_controls'] else 'does not beat'} all of them",
        "specificity            "
        + ("not measured" if evidence["specificity_rank"] is None else
           f"its own targets rank {evidence['specificity_rank']} of {evidence['competitors'] + 1} "
           f"(most lifted: {evidence['most_lifted']})"),
        f"fidelity               {evidence['fidelity']:.2f} (random controls: {controls['fidelity_mean']:.2f})",
        f"behaves most like      {decoded}"
        + ("" if evidence["decoded_rank"] is None else f"; the headword ranks {evidence['decoded_rank']}"),
        f"verbalized as          {json.dumps(evidence['verbalized'], ensure_ascii=False)}",
        f"nearest input tokens   {', '.join(json.dumps(t, ensure_ascii=False) for t in evidence['nearest_tokens'])}",
        "",
        "contributed by " + entry["contributor"]["name"] + f" ({entry['contributor']['kind']}"
        + (f", operated by {entry['contributor']['operator']}" if entry["contributor"].get("operator") else "")
        + (f", {entry['contributor']['source']}" if entry["contributor"].get("source") else "") + ")",
    ]
    if with_packet:
        lines += ["", "packet (paste into neuralese-lab decode, or inject it):", entry["packet"]]
    return "\n".join(lines)


def render_say(result):
    shown = result["template"].replace(" {}", " [" + result["word"] + "]")
    return "\n".join([
        f"{json.dumps(shown, ensure_ascii=False)}: the neuralese word {result['word']!r} "
        f"(layer {result['layer']}, {result['status']}) in the slot",
        f"  with the vector    : {json.dumps(result['with_vector'], ensure_ascii=False)}",
        f"  placeholder only   : {json.dumps(result['placeholder_only'], ensure_ascii=False)}",
        f"  word written there : {json.dumps(result['written_word'], ensure_ascii=False)}",
    ])


def render_verify(results):
    lines = [f"{'word':<12} {'layer':>5}  agrees  recorded -> measured"]
    for result in results:
        old, new = result["recorded"], result["measured"]
        failed = [name for name, ok in result["checks"].items() if not ok]
        lines.append(f"{result['word']:<12} {result['layer']:>5}  {'yes' if result['agrees'] else 'NO ':<6}  "
                     f"lift {old['lift_bits']:+.2f} -> {new['lift_bits']:+.2f}, fidelity "
                     f"{old['fidelity']:.2f} -> {new['fidelity']:.2f}"
                     + (f"  (differs: {', '.join(failed)})" if failed else ""))
    agreeing = sum(result["agrees"] for result in results)
    lines += ["", f"{agreeing} of {len(results)} entries reproduce."]
    return "\n".join(lines)
