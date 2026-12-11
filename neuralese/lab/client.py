"""Fetch logprob evidence from OpenAI-compatible or Ollama endpoints (stdlib only).

API keys come from environment variables, are sent only over HTTPS or to loopback
hosts, and are never echoed or saved. Redirects are refused so credentials cannot
be forwarded to another host. Responses are size-limited and parsed strictly.
"""

import http.client
import ipaddress
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlsplit

from ..analysis import InvalidMessage, parse_json
from .transcript import FETCH_FORMAT

MAX_RESPONSE_BYTES = 32 * 1024 * 1024
STYLES = ("openai-chat", "ollama-generate")
DEFAULT_BASE_URLS = {
    "openai-chat": "http://127.0.0.1:11434/v1",
    "ollama-generate": "http://127.0.0.1:11434",
}
DEFAULT_MODEL = "smollm2:135m"


class FetchError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _is_loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def clean_api_key(value, source="The API key"):
    """Strip surrounding whitespace; never include the key itself in an error."""
    key = (value or "").strip()
    if not key:
        raise InvalidMessage(f"{source} is not set or empty")
    if any(c.isspace() or not c.isprintable() for c in key):
        raise InvalidMessage(f"{source} contains whitespace or control characters")
    return key


def _bounded(value, name, low, high, kind=int):
    if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int):
        raise InvalidMessage(f"{name} must be a number")
    if not low <= value <= high:
        raise InvalidMessage(f"{name} must be between {low} and {high}")
    return kind(value)


def build_request(style, model, prompt, *, system=None, top_logprobs=5, max_tokens=64,
                  temperature=0.0, seed=None):
    """Return the endpoint path and JSON body requesting per-token logprobs."""
    if style not in STYLES:
        raise InvalidMessage(f"style must be one of {', '.join(STYLES)}")
    if not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise InvalidMessage("model must be nonempty text of at most 200 characters")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 100_000:
        raise InvalidMessage("prompt must be nonempty text of at most 100000 characters")
    if system is not None and (not isinstance(system, str) or len(system) > 100_000):
        raise InvalidMessage("system must be text of at most 100000 characters")
    top_logprobs = _bounded(top_logprobs, "top_logprobs", 0, 20)
    max_tokens = _bounded(max_tokens, "max_tokens", 1, 4096)
    temperature = _bounded(temperature, "temperature", 0, 2, float)
    if seed is not None:
        seed = _bounded(seed, "seed", 0, 2**31 - 1)
    if style == "openai-chat":
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "logprobs": True, "top_logprobs": top_logprobs,
        }
        if seed is not None:
            body["seed"] = seed
        return "/chat/completions", body
    if system:
        raise InvalidMessage("ollama-generate sends a raw prompt; put any system text in it")
    options = {"num_predict": max_tokens, "temperature": temperature}
    if seed is not None:
        options["seed"] = seed
    return "/api/generate", {
        "model": model, "prompt": prompt, "raw": True, "stream": False,
        "logprobs": True, "top_logprobs": top_logprobs, "options": options,
    }


def fetch(base_url, style, path, body, *, api_key=None, key_header="authorization",
          timeout=120.0):
    """POST a logprob request and return a ``neuralese-fetch/1`` evidence envelope."""
    parts = urlsplit(base_url or "")
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or (
        parts.fragment or parts.username or parts.password
    ):
        raise InvalidMessage("base URL must look like http(s)://host[:port][/path]")
    if key_header not in ("authorization", "api-key"):
        raise InvalidMessage("key_header must be authorization or api-key")
    if api_key:
        api_key = clean_api_key(api_key)
    if api_key and parts.scheme != "https" and not _is_loopback(parts.hostname):
        raise InvalidMessage("Refusing to send an API key over plain HTTP to a non-loopback host")
    url = base_url.rstrip("/") + path
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        if key_header == "api-key":
            headers["api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise FetchError(f"{url} redirected (HTTP {exc.code}); redirects are not followed") from None
        detail = exc.read(2000).decode("utf-8", "replace").strip()
        hint = ""
        if "model runner has unexpectedly stopped" in detail:
            hint = (" Hint: Ollama's model runner crashed (seen with some GPU drivers). "
                    "Run `ollama stop <model>` and retry, or use a CPU-only variant "
                    "(Modelfile: FROM <model> / PARAMETER num_gpu 0).")
        raise FetchError(f"{url} returned HTTP {exc.code}: {detail[:500]}{hint}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise FetchError(f"Cannot reach {url}: {getattr(exc, 'reason', exc)}") from None
    except (ValueError, http.client.HTTPException) as exc:
        # Messages from these can quote request headers, so report only the type.
        raise FetchError(f"Request to {url} failed ({type(exc).__name__})") from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raise FetchError("Response exceeds 32 MiB")
    try:
        document = parse_json(raw)
    except InvalidMessage as exc:
        raise FetchError(f"Response is not valid JSON: {exc}") from None
    return {
        "format": FETCH_FORMAT,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "request": {"url": url, "style": style, "body": body},
        "response": document,
    }
