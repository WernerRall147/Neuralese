"""Strict input parsing shared by the Neuralese toolkit.

Request bodies, saved API responses and packets are untrusted data. They are parsed
strictly: duplicate keys, non-finite numbers and excessive nesting are rejected
rather than silently corrected.
"""

import json
import math

MAX_BYTES = 1_048_576


class InvalidMessage(ValueError):
    pass


def parse_json(raw):
    def reject_constant(value):
        raise InvalidMessage(f"Non-finite JSON number: {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise InvalidMessage(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        result = json.loads(
            raw, parse_constant=reject_constant, object_pairs_hook=unique_object
        )
        pending = [(result, 0)]
        while pending:
            value, depth = pending.pop()
            if depth > 64:
                raise InvalidMessage("JSON nesting exceeds 64 levels")
            if isinstance(value, float) and not math.isfinite(value):
                raise InvalidMessage("JSON numbers must be finite")
            if isinstance(value, dict):
                pending.extend((child, depth + 1) for child in value.values())
            elif isinstance(value, list):
                pending.extend((child, depth + 1) for child in value)
        return result
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise InvalidMessage(f"Invalid JSON: {exc}") from exc
