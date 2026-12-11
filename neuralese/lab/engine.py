"""A small numpy runtime for Llama-family transformers that exposes the residual stream.

Supports ``model_type`` llama, qwen2 and qwen3 safetensors checkpoints (for example
SmolLM2, Qwen2.5 and Qwen3). It favours inspectability over speed: every residual
state can be captured or patched, which hosted APIs and local servers do not allow.
State ``0`` is the token embedding; state ``l`` is the residual stream after block
``l``. States are captured before the final norm.
"""

import json
from dataclasses import dataclass

import numpy as np

from .weights import DEFAULT_MODEL, ModelError, read_safetensors, resolve

SUPPORTED_TYPES = ("llama", "qwen2", "qwen3")


def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class Tokenizer:
    """Thin wrapper over a Hugging Face ``tokenizer.json``."""

    def __init__(self, path):
        try:
            from tokenizers import Tokenizer as HFTokenizer
        except ImportError as exc:
            raise ModelError(
                "Local models need the optional extra: pip install -e \".[local]\""
            ) from exc
        self._tokenizer = HFTokenizer.from_file(str(path))
        self.size = self._tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text, special=True):
        return self._tokenizer.encode(text, add_special_tokens=special).ids

    def decode(self, ids):
        return self._tokenizer.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_id(self, text):
        return self._tokenizer.token_to_id(text)


class Cache:
    def __init__(self, layers):
        self.keys = [None] * layers
        self.values = [None] * layers
        self.length = 0


@dataclass
class Forward:
    states: np.ndarray | None
    logits: np.ndarray | None


@dataclass
class _Layer:
    ln1: np.ndarray
    wqkv: np.ndarray
    bqkv: np.ndarray | None
    q_norm: np.ndarray | None
    k_norm: np.ndarray | None
    wo: np.ndarray
    ln2: np.ndarray
    wgu: np.ndarray
    wdown: np.ndarray


class Engine:
    def __init__(self, config, tensors, tokenizer, *, name="model", revision=None,
                 fingerprint=None):
        model_type = config.get("model_type")
        if model_type not in SUPPORTED_TYPES:
            raise ModelError(
                f"model_type {model_type!r} is not supported; use one of {SUPPORTED_TYPES}"
            )
        scaling = config.get("rope_scaling")
        if scaling and (scaling.get("rope_type") or scaling.get("type")) != "default":
            raise ModelError("rope_scaling variants are not supported")
        self.name, self.revision, self.fingerprint = name, revision, fingerprint
        self.model_type = model_type
        self.tokenizer = tokenizer
        self.d_model = int(config["hidden_size"])
        self.n_layers = int(config["num_hidden_layers"])
        self.n_heads = int(config["num_attention_heads"])
        self.n_kv = int(config.get("num_key_value_heads") or self.n_heads)
        self.head_dim = int(config.get("head_dim") or self.d_model // self.n_heads)
        self.eps = float(config.get("rms_norm_eps", 1e-6))
        self.max_positions = int(config.get("max_position_embeddings", 2048))
        if self.n_heads % self.n_kv:
            raise ModelError("num_attention_heads must be a multiple of num_key_value_heads")
        theta = float(config.get("rope_theta", 10000.0))
        self.inv_freq = 1.0 / theta ** (np.arange(0, self.head_dim, 2) / self.head_dim)
        eos = config.get("eos_token_id")
        self.stop_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])

        def take(key, shape=None):
            if key not in tensors:
                raise ModelError(f"Checkpoint is missing {key}")
            value = tensors.pop(key)
            if shape is not None and tuple(value.shape) != shape:
                raise ModelError(f"{key} has shape {value.shape}, expected {shape}")
            return value

        d, q_dim, kv_dim = self.d_model, self.n_heads * self.head_dim, self.n_kv * self.head_dim
        self.embed = take("model.embed_tokens.weight")
        if self.embed.ndim != 2 or self.embed.shape[1] != d:
            raise ModelError("Embedding matrix does not match hidden_size")
        self.vocab_size = self.embed.shape[0]
        # Checkpoints may pad the embedding beyond the tokenizer; never predict padding rows.
        self.output_size = min(self.vocab_size, getattr(tokenizer, "size", self.vocab_size))
        self.final_norm = take("model.norm.weight", (d,))
        head = tensors.pop("lm_head.weight", None)
        tied = config.get("tie_word_embeddings") or head is None
        self.unembed_t = (
            self.embed[:self.output_size].T if tied
            else np.ascontiguousarray(head[:self.output_size].T)
        )
        self.layers = []
        for index in range(self.n_layers):
            p = f"model.layers.{index}."
            q = take(p + "self_attn.q_proj.weight", (q_dim, d))
            k = take(p + "self_attn.k_proj.weight", (kv_dim, d))
            v = take(p + "self_attn.v_proj.weight", (kv_dim, d))
            biases = [tensors.pop(p + f"self_attn.{n}_proj.bias", None) for n in "qkv"]
            if any(b is not None for b in biases) and any(b is None for b in biases):
                raise ModelError("Partial q/k/v biases are not supported")
            gate = take(p + "mlp.gate_proj.weight")
            intermediate = gate.shape[0]
            if gate.shape != (intermediate, d):
                raise ModelError(f"{p}mlp.gate_proj.weight does not match hidden_size")
            up = take(p + "mlp.up_proj.weight", (intermediate, d))
            q_norm = tensors.pop(p + "self_attn.q_norm.weight", None)
            k_norm = tensors.pop(p + "self_attn.k_norm.weight", None)
            self.layers.append(_Layer(
                ln1=take(p + "input_layernorm.weight", (d,)),
                wqkv=np.ascontiguousarray(np.concatenate([q, k, v]).T),
                bqkv=np.concatenate(biases) if biases[0] is not None else None,
                q_norm=q_norm,
                k_norm=k_norm,
                wo=np.ascontiguousarray(take(p + "self_attn.o_proj.weight", (d, q_dim)).T),
                ln2=take(p + "post_attention_layernorm.weight", (d,)),
                wgu=np.ascontiguousarray(np.concatenate([gate, up]).T),
                wdown=np.ascontiguousarray(take(p + "mlp.down_proj.weight", (d, intermediate)).T),
            ))
        self._unit_embed = None

    @classmethod
    def load(cls, model=DEFAULT_MODEL, revision="main", *, offline=False, progress=None):
        files = resolve(model, revision, offline=offline, progress=progress)
        config = json.loads((files.directory / "config.json").read_text(encoding="utf-8"))
        tensors = {}
        for name in files.weight_files:
            tensors.update(read_safetensors(files.directory / name))
        return cls(config, tensors, Tokenizer(files.directory / "tokenizer.json"),
                   name=files.name, revision=files.revision, fingerprint=files.fingerprint)

    def info(self):
        return {
            "model": self.name, "revision": self.revision, "fingerprint": self.fingerprint,
            "model_type": self.model_type, "layers": self.n_layers, "d_model": self.d_model,
            "vocab_size": self.output_size,
        }

    def encode(self, text, limit=512):
        ids = self.tokenizer.encode(text)
        if not ids:
            raise ValueError("Text produced no tokens")
        if len(ids) > limit:
            raise ValueError(f"Text is {len(ids)} tokens; the limit is {limit}")
        return ids

    def token_text(self, token_id):
        return self.tokenizer.decode([token_id])

    def unit_embeddings(self):
        if self._unit_embed is None:
            rows = self.embed[:self.output_size]
            norms = np.linalg.norm(rows, axis=1, keepdims=True)
            self._unit_embed = rows / np.maximum(norms, 1e-12)
        return self._unit_embed

    def unembed(self, states):
        """Final norm plus unembedding: the logit lens for any residual state."""
        return rms_norm(states, self.final_norm, self.eps) @ self.unembed_t

    def _rope(self, start, count):
        angles = np.arange(start, start + count)[:, None] * self.inv_freq[None, :]
        angles = np.concatenate([angles, angles], axis=-1)[:, None, :]
        return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    @staticmethod
    def _rotate(x, cos, sin):
        half = x.shape[-1] // 2
        rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return x * cos + rotated * sin

    def _attention(self, x, layer, index, cos, sin, cache, start):
        count, hd = x.shape[0], self.head_dim
        h = rms_norm(x, layer.ln1, self.eps)
        qkv = h @ layer.wqkv
        if layer.bqkv is not None:
            qkv = qkv + layer.bqkv
        q_end, k_end = self.n_heads * hd, (self.n_heads + self.n_kv) * hd
        q = qkv[:, :q_end].reshape(count, self.n_heads, hd)
        k = qkv[:, q_end:k_end].reshape(count, self.n_kv, hd)
        v = qkv[:, k_end:].reshape(count, self.n_kv, hd)
        if layer.q_norm is not None:
            q = rms_norm(q, layer.q_norm, self.eps)
        if layer.k_norm is not None:
            k = rms_norm(k, layer.k_norm, self.eps)
        q, k = self._rotate(q, cos, sin), self._rotate(k, cos, sin)
        if cache is not None:
            if cache.keys[index] is not None:
                k = np.concatenate([cache.keys[index], k])
                v = np.concatenate([cache.values[index], v])
            cache.keys[index], cache.values[index] = k, v
        total, repeat = k.shape[0], self.n_heads // self.n_kv
        grouped = q.reshape(count, self.n_kv, repeat, hd).transpose(1, 2, 0, 3)
        # A Python float keeps float32 under NumPy 2 promotion; np.sqrt() would upcast.
        scores = grouped @ k.transpose(1, 2, 0)[:, None] * (1.0 / hd**0.5)
        future = np.arange(total)[None, :] > (start + np.arange(count))[:, None]
        scores = np.where(future, -np.inf, scores)
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores /= scores.sum(axis=-1, keepdims=True)
        out = (scores @ v.transpose(1, 0, 2)[:, None]).transpose(2, 0, 1, 3)
        return out.reshape(count, self.n_heads * hd) @ layer.wo

    def _mlp(self, x, layer):
        gate_up = rms_norm(x, layer.ln2, self.eps) @ layer.wgu
        gate, up = np.split(gate_up, 2, axis=-1)
        decay = np.exp(-np.abs(gate))  # Stable sigmoid: exp never overflows.
        sigmoid = np.where(gate >= 0, 1.0 / (1.0 + decay), decay / (1.0 + decay))
        return (gate * sigmoid * up) @ layer.wdown

    @staticmethod
    def _patch(x, layer, start, patches):
        for position, (vector, mode) in (patches or {}).get(layer, {}).items():
            offset = position - start
            if 0 <= offset < x.shape[0]:
                x[offset] = vector if mode == "replace" else x[offset] + vector
        return x

    def forward(self, ids, *, cache=None, patches=None, collect=False, logits="last"):
        """Run ``ids``; ``patches`` maps layer -> {position: (vector, "replace"|"add")}."""
        ids = np.asarray(ids, dtype=np.int64)
        start = cache.length if cache is not None else 0
        if ids.ndim != 1 or not ids.size or ids.min() < 0 or ids.max() >= self.vocab_size:
            raise ValueError("Token ids are empty or outside the vocabulary")
        if start + ids.size > self.max_positions:
            raise ValueError("Sequence exceeds the model context window")
        x = self._patch(self.embed[ids].astype(np.float32), 0, start, patches)
        states = [x.copy()] if collect else None
        cos, sin = self._rope(start, ids.size)
        for index, layer in enumerate(self.layers):
            x = x + self._attention(x, layer, index, cos, sin, cache, start)
            x = self._patch(x + self._mlp(x, layer), index + 1, start, patches)
            if collect:
                states.append(x.copy())
        if cache is not None:
            cache.length = start + ids.size
        out = None
        if logits == "last":
            out = self.unembed(x[-1:])[0]
        elif logits == "all":
            out = self.unembed(x)
        return Forward(np.stack(states) if collect else None, out)

    def generate(self, ids, max_new_tokens=16, *, patches=None, temperature=0.0, top_k=5,
                 seed=None, stop_ids=None):
        """Greedy (or sampled) continuation with per-step logprob evidence."""
        rng = np.random.default_rng(seed)
        stops = self.stop_ids if stop_ids is None else set(stop_ids)
        cache = Cache(self.n_layers)
        logits = self.forward(ids, cache=cache, patches=patches).logits
        steps = []
        for _ in range(max_new_tokens):
            logprobs = log_softmax(logits.astype(np.float64))
            if temperature > 0:
                weights = np.exp((logprobs - logprobs.max()) / temperature)
                token = int(rng.choice(logprobs.size, p=weights / weights.sum()))
            else:
                token = int(np.argmax(logprobs))
            top = np.argpartition(-logprobs, top_k)[:top_k]
            top = top[np.argsort(-logprobs[top])]
            steps.append({
                "id": token,
                "token": self.token_text(token),
                "logprob": float(logprobs[token]),
                "top": [{"id": int(t), "token": self.token_text(t), "logprob": float(logprobs[t])}
                        for t in top],
            })
            if token in stops or cache.length >= self.max_positions:
                break
            logits = self.forward([token], cache=cache).logits
        return steps
