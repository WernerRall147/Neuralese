"""Pinned, integrity-checked Hugging Face downloads and a torch-free safetensors reader.

Files are fetched from one resolved commit, verified against the hub's published
SHA-256 (weights) or git blob SHA-1 (small files), and cached under
``~/.cache/neuralese`` (override with ``NEURALESE_CACHE``). ``HF_TOKEN`` is sent
only to the hub host over HTTPS, never to redirect targets such as CDNs.
"""

import hashlib
import ipaddress
import json
import os
import re
import struct
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_MODEL_BYTES = 5 * 1024**3
REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
REVISION = re.compile(r"^[\w.-][\w./-]{0,99}$")
FILE_NAME = re.compile(r"^[\w.-]+$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
OPTIONAL_FILES = ("tokenizer_config.json", "generation_config.json")


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFiles:
    directory: Path
    name: str
    revision: str | None
    fingerprint: str
    weight_files: tuple


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def cache_root():
    return Path(os.environ.get("NEURALESE_CACHE") or Path.home() / ".cache" / "neuralese")


def hub():
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _headers_for(url):
    headers = {"User-Agent": "neuralese-lab"}
    token = os.environ.get("HF_TOKEN")
    target, home = urlsplit(url), urlsplit(hub())
    secure = target.scheme == "https" or _loopback(target.hostname)
    if token and secure and target.netloc == home.netloc:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _loopback(host):
    try:
        return host == "localhost" or ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def _request(url, method="GET", follow=True):
    for _ in range(6):
        try:
            return _OPENER.open(
                urllib.request.Request(url, headers=_headers_for(url), method=method), timeout=60
            )
        except urllib.error.HTTPError as exc:
            location = exc.headers.get("Location")
            if not (follow and 300 <= exc.code < 400 and location):
                if 300 <= exc.code < 400:
                    return exc
                hint = " (gated or private: set HF_TOKEN)" if exc.code in (401, 403) else ""
                raise ModelError(f"{url.split('?')[0]} returned HTTP {exc.code}{hint}") from None
            exc.close()
            url = urljoin(url, location)
        except (urllib.error.URLError, OSError) as exc:
            raise ModelError(f"Cannot download {url.split('?')[0]}: {getattr(exc, 'reason', exc)}") from None
    raise ModelError("Too many redirects")


def _fetch(repo, commit, name, target, budget, progress):
    url = f"{hub()}/{repo}/resolve/{commit}/{quote(name)}"
    head = _request(url, method="HEAD", follow=False)
    try:
        status, headers = head.getcode(), head.headers
    finally:
        head.close()
    redirected = 300 <= status < 400
    source = urljoin(url, headers["Location"]) if redirected else url
    etag = (headers.get("X-Linked-ETag") or headers.get("ETag") or "").removeprefix("W/").strip('"')
    expected = headers.get("X-Linked-Size") or (None if redirected else headers.get("Content-Length"))
    expected = int(expected) if expected and expected.isdigit() else None
    if expected is not None and expected > budget:
        raise ModelError(f"{name} ({expected} bytes) exceeds the remaining download budget")
    digest, size = hashlib.sha256(), 0
    handle = tempfile.NamedTemporaryFile(dir=target, prefix=".part-", delete=False)
    try:
        with handle, _request(source) as response:
            while chunk := response.read(1 << 20):
                size += len(chunk)
                if size > budget:
                    raise ModelError(f"{name} exceeds the download budget")
                digest.update(chunk)
                handle.write(chunk)
                if progress:
                    progress(name, size, expected)
        if expected is not None and size != expected:
            raise ModelError(f"{name}: expected {expected} bytes, received {size}")
        sha256 = digest.hexdigest()
        if re.fullmatch(r"[0-9a-f]{64}", etag):
            verified = "sha256"
            if sha256 != etag:
                raise ModelError(f"{name}: SHA-256 mismatch")
        elif re.fullmatch(r"[0-9a-f]{40}", etag):
            verified = "git-sha1"
            blob = hashlib.sha1(b"blob %d\0" % size)
            with open(handle.name, "rb") as stream:
                while chunk := stream.read(1 << 20):
                    blob.update(chunk)
            if blob.hexdigest() != etag:
                raise ModelError(f"{name}: git blob SHA-1 mismatch")
        else:
            verified = "unverified"
        os.replace(handle.name, target / name)
    finally:
        if os.path.exists(handle.name):
            os.unlink(handle.name)
    return {"sha256": sha256, "size": size, "verified": verified}


def _fingerprint(entries):
    lines = "".join(f"{name}:{entries[name]}\n" for name in sorted(entries))
    return hashlib.sha256(lines.encode()).hexdigest()


def _snapshot(directory, name, commit):
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        weights = tuple(manifest["weights"])
        for file_name, entry in manifest["files"].items():
            if (directory / file_name).stat().st_size != entry["size"]:
                return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    hashes = {w: manifest["files"][w]["sha256"] for w in weights}
    return ModelFiles(directory, name, commit, _fingerprint(hashes), weights)


def _weight_names(listing, read_index):
    if "model.safetensors" in listing:
        return ["model.safetensors"]
    if "model.safetensors.index.json" not in listing:
        raise ModelError("Only safetensors checkpoints are supported")
    index = read_index()
    shards = sorted(set(index.get("weight_map", {}).values()))
    if not shards or not all(
        isinstance(s, str) and FILE_NAME.match(s) and s.endswith(".safetensors") and s in listing
        for s in shards
    ):
        raise ModelError("Invalid model.safetensors.index.json")
    return shards


def _download(repo, revision, root, progress):
    with _request(f"{hub()}/api/models/{repo}/revision/{quote(revision, safe='')}") as response:
        info = json.loads(response.read(16 << 20))
    commit = info.get("sha") if isinstance(info, dict) else None
    if not isinstance(commit, str) or not COMMIT.match(commit):
        raise ModelError("Hub did not return a commit for that revision")
    listing = {
        s["rfilename"] for s in info.get("siblings", [])
        if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
    }
    for required in ("config.json", "tokenizer.json"):
        if required not in listing:
            raise ModelError(f"{repo} has no {required}; a Hugging Face tokenizer.json is required")
    target = root / "snapshots" / commit
    target.mkdir(parents=True, exist_ok=True)
    files, budget = {}, MAX_MODEL_BYTES

    def get(name):
        nonlocal budget
        files[name] = _fetch(repo, commit, name, target, budget, progress)
        budget -= files[name]["size"]

    for name in ("config.json", "tokenizer.json") + OPTIONAL_FILES:
        if name in listing:
            get(name)

    def read_index():
        get("model.safetensors.index.json")
        return json.loads((target / "model.safetensors.index.json").read_text(encoding="utf-8"))

    weights = _weight_names(listing, read_index)
    for name in weights:
        get(name)
    manifest = {"repo": repo, "commit": commit, "weights": weights, "files": files}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ref = root / "refs" / revision.replace("/", "--")
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(commit, encoding="utf-8")
    return _snapshot(target, repo, commit)


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _local(directory):
    for required in ("config.json", "tokenizer.json"):
        if not (directory / required).is_file():
            raise ModelError(f"{directory} has no {required}")
    listing = {p.name for p in directory.iterdir() if p.is_file()}
    weights = _weight_names(listing, lambda: json.loads(
        (directory / "model.safetensors.index.json").read_text(encoding="utf-8")
    ))
    hashes = {name: _file_sha256(directory / name) for name in weights}
    return ModelFiles(directory, directory.name, None, _fingerprint(hashes), tuple(weights))


def resolve(model=DEFAULT_MODEL, revision="main", *, offline=False, progress=None):
    """Return verified local files for a model directory or ``org/name`` hub repository."""
    candidate = Path(model).expanduser()
    if candidate.is_dir():
        return _local(candidate)
    if not REPO_ID.match(model or "") or ".." in model:
        raise ModelError(f"{model!r} is neither a model directory nor an org/name repository")
    if not REVISION.match(revision or "") or ".." in revision:
        raise ModelError("Invalid revision")
    root = cache_root() / "models" / model.replace("/", "--")
    ref = root / "refs" / revision.replace("/", "--")
    commit = revision if COMMIT.match(revision) else (
        ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
    )
    if commit and COMMIT.match(commit):
        cached = _snapshot(root / "snapshots" / commit, model, commit)
        if cached:
            return cached
    if offline:
        raise ModelError(f"{model}@{revision} is not cached; run once online first")
    return _download(model, revision, root, progress)


_DTYPES = {"F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2)}


def read_safetensors(path):
    """Load F32/F16/BF16 tensors from a safetensors file as float32 numpy arrays."""
    import numpy as np

    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ModelError(f"{path} is not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > 100 << 20 or 8 + length >= size:
            raise ModelError(f"{path} has an invalid safetensors header")
        try:
            header = json.loads(handle.read(length))
        except ValueError as exc:
            raise ModelError(f"{path} has an invalid safetensors header") from exc
    if not isinstance(header, dict):
        raise ModelError(f"{path} has an invalid safetensors header")
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + length)
    tensors = {}
    try:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict) or info.get("dtype") not in _DTYPES:
                raise ModelError(f"{name}: unsupported tensor entry")
            (layout, itemsize), shape = _DTYPES[info["dtype"]], info.get("shape")
            offsets = info.get("data_offsets")
            if not isinstance(shape, list) or not all(
                isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in shape
            ):
                raise ModelError(f"{name}: invalid shape")
            if not (isinstance(offsets, list) and len(offsets) == 2
                    and all(isinstance(n, int) and not isinstance(n, bool) for n in offsets)):
                raise ModelError(f"{name}: invalid data offsets")
            begin, end = offsets
            count = int(np.prod(shape, dtype=np.int64))
            if not 0 <= begin <= end <= data.size or end - begin != count * itemsize:
                raise ModelError(f"{name}: data offsets do not match its shape")
            raw = data[begin:end]
            if info["dtype"] == "BF16":
                array = (raw.view(layout).astype(np.uint32) << 16).view(np.float32)
            else:
                array = raw.view(layout).astype(np.float32)
            tensors[name] = array.reshape(shape)
    finally:
        del data
    return tensors
