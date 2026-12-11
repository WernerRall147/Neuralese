"""Portable neuralese packets: residual vectors plus the provenance needed to read them.

A packet is only meaningful to a receiver running the same weights (fingerprint)
at the same layer. Two encodings carry identical content: a JSON object for APIs
and a compact ``NL1:`` string for copy and paste. Standard library only.
"""

import base64
import binascii
import json
import math
import re
import struct
import zlib

from ..analysis import InvalidMessage, parse_json

FORMAT = "neuralese-packet/1"
PREFIX = "NL1:"
MAX_DIM = 16384
MAX_COUNT = 4096
MAX_VALUES = 4_000_000
MAX_ABS = 1e8
MAX_COMPACT_CHARS = 16 << 20
_FORMATS = {"float16": ("e", 2), "float32": ("f", 4)}
_FLOAT16_MAX = 65504.0


class PacketError(InvalidMessage):
    pass


class PacketMismatch(PacketError):
    """The packet was written by different weights or dimensions than the reader's."""


def pack(vectors, *, model, fingerprint, layer, dtype=None, note=None):
    rows = [[float(x) for x in vector] for vector in vectors]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise PacketError("Vectors must be a nonempty list of equal-length rows")
    values = [x for row in rows for x in row]
    if not all(math.isfinite(x) and abs(x) <= MAX_ABS for x in values):
        raise PacketError(f"Vectors must be finite and at most {MAX_ABS:g} in magnitude")
    if dtype is None:
        dtype = "float16" if max(abs(x) for x in values) < _FLOAT16_MAX else "float32"
    if dtype not in _FORMATS:
        raise PacketError("dtype must be float16 or float32")
    code, _ = _FORMATS[dtype]
    try:
        data = struct.pack(f"<{len(values)}{code}", *values)
    except (OverflowError, struct.error) as exc:
        raise PacketError(f"Values do not fit {dtype}") from exc
    packet = {
        "format": FORMAT, "model": model, "fingerprint": fingerprint, "layer": int(layer),
        "dtype": dtype, "dim": len(rows[0]), "count": len(rows),
        "data": base64.b64encode(data).decode("ascii"),
    }
    if note:
        packet["note"] = note
    return validate(packet)


def to_compact(packet):
    header = {key: value for key, value in packet.items() if key not in ("data", "vectors")}
    blob = json.dumps(header, separators=(",", ":")).encode()
    raw = struct.pack("<I", len(blob)) + blob + base64.b64decode(packet["data"])
    return PREFIX + base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode("ascii").rstrip("=")


def _from_compact(text):
    if len(text) > MAX_COMPACT_CHARS:
        raise PacketError("Compact packet is too large")
    body = text[len(PREFIX):].strip()
    try:
        compressed = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        inflater = zlib.decompressobj()
        raw = inflater.decompress(compressed, MAX_VALUES * 4 + (1 << 20))
        if inflater.unconsumed_tail or not inflater.eof:
            raise PacketError("Compact packet is truncated or too large")
        (length,) = struct.unpack_from("<I", raw)
        header = parse_json(raw[4:4 + length])
    except (binascii.Error, zlib.error, struct.error, ValueError) as exc:
        raise PacketError(f"Invalid compact packet: {exc}") from exc
    if not isinstance(header, dict) or "data" in header:
        raise PacketError("Invalid compact packet header")
    header["data"] = base64.b64encode(raw[4 + length:]).decode("ascii")
    return header


def load(value):
    """Parse a packet from a dict, JSON text, or compact string and validate it."""
    if isinstance(value, str):
        stripped = value.strip()
        value = _from_compact(stripped) if stripped.startswith(PREFIX) else parse_json(stripped)
    return validate(value)


def validate(packet):
    if not isinstance(packet, dict):
        raise PacketError("Packet must be an object")
    allowed = {"format", "model", "fingerprint", "layer", "dtype", "dim", "count", "data", "note"}
    if set(packet) - allowed:
        raise PacketError("Unknown packet fields: " + ", ".join(sorted(set(packet) - allowed)))
    if packet.get("format") != FORMAT:
        raise PacketError(f"format must be {FORMAT}")
    if not isinstance(packet.get("model"), str) or not 0 < len(packet["model"]) <= 200:
        raise PacketError("model must be text of at most 200 characters")
    fingerprint = packet.get("fingerprint")
    if fingerprint is not None and not (
        isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-f]{64}", fingerprint)
    ):
        raise PacketError("fingerprint must be a SHA-256 hex digest or null")
    if "note" in packet and (not isinstance(packet["note"], str) or len(packet["note"]) > 500):
        raise PacketError("note must be text of at most 500 characters")
    for key, high in (("layer", 1000), ("dim", MAX_DIM), ("count", MAX_COUNT)):
        value = packet.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not (
            (0 if key == "layer" else 1) <= value <= high
        ):
            raise PacketError(f"{key} is out of range")
    if packet["dim"] * packet["count"] > MAX_VALUES:
        raise PacketError("Packet holds too many values")
    if packet.get("dtype") not in _FORMATS:
        raise PacketError("dtype must be float16 or float32")
    code, size = _FORMATS[packet["dtype"]]
    try:
        data = base64.b64decode(packet.get("data", ""), validate=True)
    except (binascii.Error, TypeError, ValueError) as exc:
        raise PacketError("data must be base64") from exc
    total = packet["dim"] * packet["count"]
    if len(data) != total * size:
        raise PacketError("data length does not match dim, count, and dtype")
    flat = struct.unpack(f"<{total}{code}", data)
    if not all(math.isfinite(x) and abs(x) <= MAX_ABS for x in flat):
        raise PacketError(f"Packet values must be finite and at most {MAX_ABS:g} in magnitude")
    dim = packet["dim"]
    return {**packet, "fingerprint": fingerprint,
            "vectors": [list(flat[i:i + dim]) for i in range(0, total, dim)]}
