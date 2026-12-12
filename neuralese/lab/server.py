"""Loopback lab API and web UI for probability transcripts, layer transcripts and packets.

Mirrors the gateway's posture: loopback bind by default, bearer token, Host and
Origin checks, strict JSON bodies of at most 1 MiB, and no request logging. The
upstream URL and API key are fixed at startup, so requests cannot redirect the
server to other hosts. Nothing is stored.
"""

import hmac
import json
import logging
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..analysis import MAX_BYTES, InvalidMessage, parse_json
from . import client, transcript
from .client import FetchError
from .packet import PacketMismatch
from .weights import ModelError

LOG = logging.getLogger(__name__)
ACTIONS = ("fetch", "parse", "lens", "profile", "talk", "encode", "decode", "compose")
STATIC = Path(__file__).resolve().parent.parent / "static" / "lab.html"


class Body:
    """Strict, bounded access to request fields."""

    def __init__(self, data, allowed):
        if not isinstance(data, dict):
            raise InvalidMessage("Request body must be a JSON object")
        unknown = set(data) - set(allowed)
        if unknown:
            raise InvalidMessage("Unknown fields: " + ", ".join(sorted(unknown)))
        self.data = data

    def text(self, key, limit=4000, required=True, default=None):
        value = self.data.get(key, default)
        if value is None and not required:
            return None
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise InvalidMessage(f"{key} must be nonempty text of at most {limit} characters")
        return value

    def number(self, key, low, high, default, kind=int):
        value = self.data.get(key)
        if value is None:
            return default
        allowed = (int, float) if kind is float else int
        if isinstance(value, bool) or not isinstance(value, allowed) or not low <= value <= high:
            raise InvalidMessage(f"{key} must be a number between {low} and {high}")
        return kind(value)

    def flag(self, key, default=False):
        value = self.data.get(key, default)
        if not isinstance(value, bool):
            raise InvalidMessage(f"{key} must be true or false")
        return value


class LabService:
    """Executes lab actions; local-model work is serialized behind one lock."""

    def __init__(self, engine=None, upstream=None):
        self.engine = engine
        self.upstream = upstream
        self._lock = threading.Lock()

    def info(self):
        upstream = None
        if self.upstream:
            upstream = {key: self.upstream[key] for key in ("base_url", "style", "model")}
            upstream["api_key_configured"] = bool(self.upstream.get("api_key"))
        return {
            "local_model": self.engine.info() if self.engine else None,
            "upstream": upstream,
            "actions": list(ACTIONS),
        }

    def run(self, action, data):
        if action not in ACTIONS:
            raise LookupError(action)
        if action in ("fetch", "parse"):
            return getattr(self, f"_{action}")(data)
        if self.engine is None:
            raise ModelError("No local model is loaded; start the server without --no-local")
        with self._lock:
            return getattr(self, f"_{action}")(data)

    def _fetch(self, data):
        if not self.upstream:
            raise ModelError("No upstream endpoint is configured")
        body = Body(data, {"prompt", "system", "model", "top_logprobs", "max_tokens",
                           "temperature", "seed"})
        upstream = self.upstream
        path, request = client.build_request(
            upstream["style"], body.text("model", 200, False) or upstream["model"],
            body.text("prompt", 20000), system=body.text("system", 20000, False),
            top_logprobs=body.number("top_logprobs", 0, 20, 5),
            max_tokens=body.number("max_tokens", 1, 512, 64),
            temperature=body.number("temperature", 0, 2, 0.0, float),
            seed=body.number("seed", 0, 2**31 - 1, None),
        )
        envelope = client.fetch(
            upstream["base_url"], upstream["style"], path, request,
            api_key=upstream.get("api_key"), key_header=upstream.get("key_header", "authorization"),
        )
        return {**transcript.analyze(transcript.normalize(envelope)), "raw": envelope}

    def _parse(self, data):
        body = Body(data, {"response"})
        return transcript.analyze(transcript.normalize(body.data.get("response")))

    def _lens(self, data):
        from . import lens
        body = Body(data, {"text", "top_k"})
        return lens.layer_transcript(self.engine, body.text("text"), body.number("top_k", 1, 10, 3))

    def _profile(self, data):
        from . import lens
        return lens.layer_profile(self.engine, Body(data, {"text"}).text("text"))

    def _talk(self, data):
        from . import communicate
        body = Body(data, {"prompt", "chat", "system", "max_tokens", "temperature", "seed", "lens"})
        return communicate.talk(
            self.engine, body.text("prompt"), max_new_tokens=body.number("max_tokens", 1, 128, 32),
            temperature=body.number("temperature", 0, 2, 0.0, float),
            seed=body.number("seed", 0, 2**31 - 1, None), chat=body.flag("chat"),
            system=body.text("system", 4000, False), with_lens=body.flag("lens"),
        )

    def _encode(self, data):
        from . import communicate
        body = Body(data, {"text", "layer", "dtype", "note"})
        dtype = body.data.get("dtype")
        if dtype not in (None, "float16", "float32"):
            raise InvalidMessage("dtype must be float16, float32 or null")
        layer = body.number("layer", 0, self.engine.n_layers, round(self.engine.n_layers / 6))
        return communicate.encode(self.engine, body.text("text"), layer, dtype,
                                  body.text("note", 500, False))

    def _decode(self, data):
        from . import communicate
        body = Body(data, {"packet", "verbalize", "allow_mismatch", "top_k"})
        packet = body.data.get("packet")
        if not isinstance(packet, (dict, str)):
            raise InvalidMessage("packet must be a packet object or a compact NL1: string")
        return communicate.decode(
            self.engine, packet, verbal=body.flag("verbalize", True),
            allow_mismatch=body.flag("allow_mismatch"), top_k=body.number("top_k", 1, 20, 5),
        )

    def _compose(self, data):
        from . import communicate
        body = Body(data, {"expression", "layer", "into", "max_tokens", "context", "verbalize"})
        return communicate.compose(
            self.engine, body.text("expression", 1000), body.number("layer", 0, self.engine.n_layers, 0),
            into=body.text("into", 2000, False), max_new_tokens=body.number("max_tokens", 1, 64, 16),
            context=body.text("context", 500, False) or "The word{}",
            verbal=body.flag("verbalize", True),
        )


def _jsonable(value):
    return value.item() if hasattr(value, "item") else str(value)


def make_server(service, token, port=8766, host="127.0.0.1", allowed_hosts=()):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Never log prompts, packets, authorization headers or query strings.
            pass

        def respond(self, status, body, content_type="application/json"):
            if content_type == "application/json" and not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False, default=_jsonable).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; connect-src 'self'; "
                "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def authorized(self):
            port_ = self.server.server_port
            hosts = {f"127.0.0.1:{port_}", f"localhost:{port_}", *allowed_hosts}
            if self.headers.get("Host") not in hosts:
                self.respond(403, {"error": "Invalid Host"})
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers.get('Host')}":
                self.respond(403, {"error": "Cross-origin requests are forbidden"})
                return False
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                self.respond(401, {"error": "Bearer token required"})
                return False
            return True

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.respond(200, STATIC.read_bytes(), "text/html; charset=utf-8")
            elif not self.authorized():
                return
            elif path == "/api/lab/info":
                self.respond(200, service.info())
            else:
                self.respond(404, {"error": "Not found"})

        def do_POST(self):
            if not self.authorized():
                return
            parts = urlsplit(self.path).path.strip("/").split("/")
            if len(parts) != 3 or parts[:2] != ["api", "lab"] or parts[2] not in ACTIONS:
                self.respond(404, {"error": "Not found"})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond(415, {"error": "Content-Type must be application/json"})
                return
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) != 1:
                self.respond(400, {"error": "One Content-Length and no Transfer-Encoding required"})
                return
            try:
                length = int(lengths[0])
            except ValueError:
                self.respond(400, {"error": "Invalid Content-Length"})
                return
            if length < 1 or length > MAX_BYTES:
                self.respond(413, {"error": "Body must be between 1 byte and 1 MiB"})
                return
            self.connection.settimeout(10)
            try:
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise InvalidMessage("Incomplete request body")
                result = service.run(parts[2], parse_json(raw))
                try:
                    payload = json.dumps(result, allow_nan=False, default=_jsonable).encode()
                except ValueError:
                    raise InvalidMessage(
                        "The inputs produced non-finite values; use smaller magnitudes"
                    ) from None
            except TimeoutError:
                self.respond(408, {"error": "Request body timed out"})
            except PacketMismatch as exc:
                self.respond(409, {"error": str(exc)})
            except (InvalidMessage, ValueError) as exc:
                self.respond(400, {"error": str(exc)})
            except FetchError as exc:
                self.respond(502, {"error": str(exc)})
            except ModelError as exc:
                self.respond(503, {"error": str(exc)})
            except Exception:
                LOG.exception("Lab action failed")
                self.respond(500, {"error": "Lab action failed; check server logs"})
            else:
                self.respond(200, payload)

    return ThreadingHTTPServer((host, port), Handler)


def run(args):
    from .cli import load_engine

    if not 0 <= args.port <= 65535:
        raise InvalidMessage("--port must be between 0 and 65535")
    token = os.environ.get("NEURALESE_LAB_TOKEN") or secrets.token_urlsafe(32)
    if len(token) < 24 or not token.isascii() or any(c.isspace() for c in token):
        raise InvalidMessage("NEURALESE_LAB_TOKEN must be at least 24 ASCII characters without whitespace")
    key = None
    if args.api_key_env:
        key = client.clean_api_key(os.environ.get(args.api_key_env),
                                   f"Environment variable {args.api_key_env}")
    base_url = args.upstream or client.DEFAULT_BASE_URLS[args.upstream_style]
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise InvalidMessage("--upstream must be an http(s) URL")
    upstream = {"base_url": base_url, "style": args.upstream_style, "model": args.upstream_model,
                "api_key": key, "key_header": args.key_header}
    engine = None if args.no_local else load_engine(args.model, args.revision, args.offline)
    with make_server(LabService(engine, upstream), token, args.port, args.host,
                     tuple(args.allow_host)) as server:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"Listening on {args.host}. Only do this inside a container whose port is "
                  "published to 127.0.0.1.", flush=True)
        print(f"Neuralese Lab: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"API token (keep private): {token}", flush=True)
        print(f"Local model: {engine.name if engine else 'none'} | upstream: {base_url} "
              f"({args.upstream_style}, {args.upstream_model})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
