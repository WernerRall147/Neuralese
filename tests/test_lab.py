import base64
import hashlib
import http.client
import importlib.util
import json
import math
import os
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from neuralese.analysis import InvalidMessage
from neuralese.lab import client, packet, transcript
from neuralese.lab.client import FetchError

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

    from neuralese.lab import communicate, lens, weights
    from neuralese.lab.engine import Cache, Engine, log_softmax
    from neuralese.lab.server import LabService, make_server


def chat_response(steps, model="tiny-upstream"):
    content = []
    for token, logprob, alternatives in steps:
        top = [{"token": t, "logprob": lp, "bytes": list(t.encode())} for t, lp in alternatives]
        content.append({"token": token, "logprob": logprob, "bytes": list(token.encode()),
                        "top_logprobs": top})
    return {"model": model, "choices": [{"message": {"content": "".join(s[0] for s in steps)},
                                         "logprobs": {"content": content}}]}


SAMPLE = chat_response([
    ("The", math.log(0.5), [("The", math.log(0.5)), ("A", math.log(0.25))]),
    (" sky", math.log(0.9), [(" sky", math.log(0.9)), (" sea", math.log(0.05))]),
    (" is", math.log(0.2), [(" was", math.log(0.6)), (" is", math.log(0.2))]),
])


class Recorder:
    """A loopback HTTP server whose responses are produced by ``route``."""

    def __init__(self, route):
        self.requests = []
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                recorder.requests.append((self.command, self.path, dict(self.headers), body))
                status, headers, payload = route(self.command, self.path, body)
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            do_GET = do_POST = do_HEAD = _serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class TranscriptTests(unittest.TestCase):
    def test_entropy_bound_branches_and_bytes(self):
        result = transcript.analyze(transcript.normalize(SAMPLE))
        first, second, third = result["steps"]
        # Visible 0.5 and 0.25 plus 0.25 unseen mass treated as one outcome: 1.5 bits.
        self.assertAlmostEqual(first["entropy_bits_lower_bound"], 1.5)
        self.assertFalse(first["branch"])
        self.assertFalse(second["branch"])
        self.assertTrue(third["branch"])
        self.assertEqual(third["rank"], 2)
        self.assertEqual(result["summary"]["branch_points"], [2])
        mean_bits = -(math.log2(0.5) + math.log2(0.9) + math.log2(0.2)) / 3
        self.assertAlmostEqual(result["summary"]["perplexity"], 2 ** mean_bits)
        self.assertEqual(result["text"], "The sky is")
        self.assertIn("{ is| was}", transcript.render(result))

    def test_sentinel_logprob_is_flagged_not_averaged(self):
        sampled = chat_response([
            ("A", math.log(0.5), [("A", math.log(0.5))]),
            ("zebra", transcript.SENTINEL_LOGPROB, [("B", math.log(0.4))]),
        ])
        result = transcript.analyze(transcript.normalize(sampled))
        self.assertTrue(result["steps"][1]["outside_reported_top"])
        self.assertEqual(result["summary"]["tokens_outside_reported_top"], 1)
        self.assertAlmostEqual(result["summary"]["perplexity"], 2.0)
        self.assertIn("excluded from perplexity", transcript.render(result))

    def test_split_utf8_tokens_rebuild_text(self):
        steps = [{"token": "caf", "logprob": -0.1, "bytes": [99, 97, 102]},
                 {"token": "\\xc3", "logprob": -0.1, "bytes": [195]},
                 {"token": "\\xa9", "logprob": -0.1, "bytes": [169]}]
        result = transcript.normalize({"logprobs": steps, "response": "café"})
        self.assertEqual(result["source_format"], "ollama")
        self.assertEqual(result["text"], "café")

    def test_legacy_completions_and_fetch_envelope(self):
        legacy = {"choices": [{"text": " x", "logprobs": {
            "tokens": ["Hi", " x"], "token_logprobs": [None, -0.5],
            "top_logprobs": [None, {" x": -0.5, " y": -1.5}]}}]}
        result = transcript.normalize(legacy)
        self.assertEqual(result["source_format"], "openai-completions")
        self.assertEqual([s["token"] for s in result["steps"]], [" x"])
        self.assertEqual([a["token"] for a in result["steps"][0]["top"]], [" x", " y"])
        envelope = {"format": transcript.FETCH_FORMAT, "request": {"style": "openai-chat"},
                    "response": SAMPLE}
        self.assertEqual(transcript.normalize(envelope)["request"], {"style": "openai-chat"})
        rendered = transcript.superposition([{"token": "a", "branch": True,
                                              "alternatives": [{"token": "\n"}]}])
        self.assertEqual(rendered, "{a|\\n}")

    def test_rejects_missing_or_invalid_logprobs(self):
        for document in (
            {"choices": [{"message": {"content": "hi"}}]},
            {"choices": []},
            {"logprobs": [{"token": "a", "logprob": 0.5}]},
            {"logprobs": [{"token": "a", "logprob": float("nan")}]},
            {"logprobs": [{"token": "a", "logprob": -10**400}]},
            {"logprobs": [{"token": "a", "logprob": -1, "bytes": [256]}]},
            {"logprobs": [{"token": 1, "logprob": -1}]},
            {"logprobs": []},
            {"unexpected": True},
            [],
        ):
            with self.subTest(document=str(document)[:80]), self.assertRaises(InvalidMessage):
                transcript.normalize(document)

    def test_extreme_logprobs_stay_finite(self):
        steps = [{"token": "a", "logprob": -800.0,
                  "top_logprobs": [{"token": "b", "logprob": -0.1}, {"token": "c", "logprob": -1.7e308}]}]
        result = transcript.analyze(transcript.normalize({"logprobs": steps}))
        self.assertIsNone(result["summary"]["perplexity"])
        json.dumps(result, allow_nan=False)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.upstream = Recorder(self.route)
        self.addCleanup(self.upstream.close)

    def route(self, method, path, body):
        if path == "/v1/chat/completions":
            return 200, {"Content-Type": "application/json"}, json.dumps(SAMPLE).encode()
        if path == "/redirect/chat/completions":
            return 307, {"Location": "http://example.invalid/steal"}, b""
        if path == "/bad/chat/completions":
            return 200, {}, b"not json"
        return 500, {}, b"upstream exploded"

    def test_fetch_sends_logprob_request_and_key(self):
        path, body = client.build_request("openai-chat", "m", "hello", system="be brief",
                                          top_logprobs=3, max_tokens=4)
        envelope = client.fetch(self.upstream.url + "/v1", "openai-chat", path, body,
                                api_key="secret-key")
        method, request_path, headers, raw = self.upstream.requests[-1]
        sent = json.loads(raw)
        self.assertEqual((method, request_path), ("POST", "/v1/chat/completions"))
        self.assertTrue(sent["logprobs"])
        self.assertEqual(sent["top_logprobs"], 3)
        self.assertEqual(sent["messages"][0], {"role": "system", "content": "be brief"})
        self.assertEqual(headers["Authorization"], "Bearer secret-key")
        self.assertNotIn("secret-key", json.dumps(envelope))
        self.assertEqual(transcript.normalize(envelope)["text"], "The sky is")
        client.fetch(self.upstream.url + "/v1", "openai-chat", path, body, api_key="secret-key\r\n")
        self.assertEqual(self.upstream.requests[-1][2]["Authorization"], "Bearer secret-key")
        with self.assertRaises(InvalidMessage) as caught:
            client.fetch(self.upstream.url + "/v1", "openai-chat", path, body,
                         api_key="sk-UNIQUE\r\nVALUE")
        self.assertNotIn("UNIQUE", str(caught.exception))

    def test_ollama_generate_request_is_raw(self):
        path, body = client.build_request("ollama-generate", "m", "The capital is", seed=7)
        self.assertEqual(path, "/api/generate")
        self.assertTrue(body["raw"])
        self.assertEqual(body["options"]["seed"], 7)
        with self.assertRaises(InvalidMessage):
            client.build_request("ollama-generate", "m", "x", system="not supported in raw mode")

    def test_refusals_and_upstream_errors(self):
        for kwargs in ({"top_logprobs": 21}, {"max_tokens": 0}, {"temperature": 3},
                       {"style": "unknown"}, {"prompt": " "}):
            arguments = {"style": "openai-chat", "model": "m", "prompt": "hi", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(InvalidMessage):
                client.build_request(arguments.pop("style"), arguments.pop("model"),
                                     arguments.pop("prompt"), **arguments)
        path, body = client.build_request("openai-chat", "m", "hi")
        with self.assertRaises(InvalidMessage):
            client.fetch("http://example.com/v1", "openai-chat", path, body, api_key="k")
        with self.assertRaises(InvalidMessage):
            client.fetch("ftp://127.0.0.1/v1", "openai-chat", path, body)
        for prefix, fragment in (("/redirect", "redirects are not followed"),
                                 ("/bad", "not valid JSON"), ("/missing", "HTTP 500")):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(FetchError, fragment):
                client.fetch(self.upstream.url + prefix, "openai-chat", path, body)


class PacketTests(unittest.TestCase):
    def test_round_trips_and_precision(self):
        vectors = [[0.5, -1.25, 3.0], [1e-3, 2.0, -4.0]]
        made = packet.pack(vectors, model="m", fingerprint="a" * 64, layer=3, note="hi")
        self.assertEqual(made["dtype"], "float16")
        for form in (packet.to_compact(made), json.dumps({k: v for k, v in made.items()
                                                          if k != "vectors"})):
            loaded = packet.load(form)
            self.assertEqual((loaded["layer"], loaded["count"], loaded["note"]), (3, 2, "hi"))
            for row, original in zip(loaded["vectors"], vectors):
                for value, expected in zip(row, original):
                    self.assertAlmostEqual(value, expected, delta=abs(expected) * 1e-3)
        self.assertEqual(packet.pack([[70000.0]], model="m", fingerprint=None, layer=0)["dtype"],
                         "float32")

    def test_rejects_malformed_packets(self):
        good = {k: v for k, v in packet.pack([[1.0, 2.0]], model="m", fingerprint=None,
                                             layer=0).items() if k != "vectors"}
        compact = packet.to_compact(good)
        nan = base64.b64encode(struct.pack("<2f", 1.0, float("nan"))).decode()
        huge = base64.b64encode(struct.pack("<2f", 1.0, 1e20)).decode()
        for bad in (
            {**good, "extra": 1}, {**good, "fingerprint": "xyz"}, {**good, "dim": 3},
            {**good, "data": "!!"}, {**good, "layer": -1}, {**good, "format": "other"},
            {**good, "dtype": "float32", "data": nan}, {**good, "dtype": "float32", "data": huge},
            compact[:-8], "NL1:", [],
        ):
            with self.subTest(bad=str(bad)[:60]), self.assertRaises(packet.PacketError):
                packet.load(bad)
        unsigned = {k: v for k, v in good.items() if k != "fingerprint"}
        self.assertIsNone(packet.load(unsigned)["fingerprint"])


def char_tokenizer():
    alphabet = "<>abcdefghijklmnopqrstuvwxyz .,"

    class CharTokenizer:
        size = len(alphabet)

        def encode(self, text, special=True):
            return [alphabet.index(c) for c in text.lower() if c in alphabet[2:]]

        def decode(self, ids):
            return "".join(alphabet[i] for i in ids)

        def token_id(self, text):
            return alphabet.index(text) if len(text) == 1 and text in alphabet else None

    return CharTokenizer()


def tiny_tensors(qwen, seed=0, padding=0):
    rng = np.random.default_rng(seed)
    d, heads, kv, hd, inner = 16, 4, 2, 4, 24
    vocab = char_tokenizer().size + padding

    def w(*shape):
        return rng.normal(0, 0.4, shape).astype(np.float32)

    tensors = {"model.embed_tokens.weight": w(vocab, d), "model.norm.weight": 1 + w(d)}
    for i in range(2):
        p = f"model.layers.{i}."
        tensors.update({
            p + "input_layernorm.weight": 1 + w(d), p + "post_attention_layernorm.weight": 1 + w(d),
            p + "self_attn.q_proj.weight": w(heads * hd, d), p + "self_attn.k_proj.weight": w(kv * hd, d),
            p + "self_attn.v_proj.weight": w(kv * hd, d), p + "self_attn.o_proj.weight": w(d, heads * hd),
            p + "mlp.gate_proj.weight": w(inner, d), p + "mlp.up_proj.weight": w(inner, d),
            p + "mlp.down_proj.weight": w(d, inner),
        })
        if qwen:
            tensors.update({p + f"self_attn.{n}_proj.bias": w(m * hd) for n, m in
                            (("q", heads), ("k", kv), ("v", kv))})
            tensors.update({p + "self_attn.q_norm.weight": 1 + w(hd),
                            p + "self_attn.k_norm.weight": 1 + w(hd)})
    config = {"model_type": "qwen3" if qwen else "llama", "hidden_size": d, "num_hidden_layers": 2,
              "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": hd,
              "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 64,
              "tie_word_embeddings": True, "eos_token_id": 0}
    return config, tensors


def tiny_engine(qwen=False, fingerprint="0" * 64, seed=0, padding=0):
    config, tensors = tiny_tensors(qwen, seed, padding)
    return Engine(config, tensors, char_tokenizer(), name="tiny", fingerprint=fingerprint)


def reference_logits(config, t, ids):
    """Loop-based reference: one head and one position at a time, HF rotate-half RoPE."""
    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w

    def rope(vec, pos):
        half = len(vec) // 2
        freq = pos / 10000.0 ** (np.arange(half) * 2 / len(vec))
        cos, sin = np.cos(np.concatenate([freq, freq])), np.sin(np.concatenate([freq, freq]))
        return vec * cos + np.concatenate([-vec[half:], vec[:half]]) * sin

    heads, kv, hd = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    x = t["model.embed_tokens.weight"][ids].astype(np.float64)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}.self_attn."
        h = rms(x, t[f"model.layers.{i}.input_layernorm.weight"])
        q, k, v = (h @ t[p + f"{n}_proj.weight"].T + t.get(p + f"{n}_proj.bias", 0) for n in "qkv")
        out = np.zeros((len(ids), heads * hd))
        for head in range(heads):
            group = head // (heads // kv)
            qs, ks, vs = q[:, head * hd:(head + 1) * hd], k[:, group * hd:(group + 1) * hd], v[:, group * hd:(group + 1) * hd]
            if p + "q_norm.weight" in t:
                qs, ks = rms(qs, t[p + "q_norm.weight"]), rms(ks, t[p + "k_norm.weight"])
            qs = np.array([rope(row, pos) for pos, row in enumerate(qs)])
            ks = np.array([rope(row, pos) for pos, row in enumerate(ks)])
            for pos in range(len(ids)):
                scores = ks[:pos + 1] @ qs[pos] / np.sqrt(hd)
                weights_ = np.exp(scores - scores.max())
                out[pos, head * hd:(head + 1) * hd] = (weights_ / weights_.sum()) @ vs[:pos + 1]
        x = x + out @ t[p + "o_proj.weight"].T
        m = f"model.layers.{i}.mlp."
        h = rms(x, t[f"model.layers.{i}.post_attention_layernorm.weight"])
        gate = h @ t[m + "gate_proj.weight"].T
        x = x + (gate / (1 + np.exp(-gate)) * (h @ t[m + "up_proj.weight"].T)) @ t[m + "down_proj.weight"].T
    return rms(x, t["model.norm.weight"]) @ t["model.embed_tokens.weight"].T


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class EngineTests(unittest.TestCase):
    def test_matches_loop_reference_for_llama_and_qwen3(self):
        ids = [5, 9, 2, 17, 3, 11]
        for qwen in (False, True):
            with self.subTest(qwen=qwen):
                config, tensors = tiny_tensors(qwen)
                expected = reference_logits(config, dict(tensors), ids)
                engine = Engine(config, tensors, char_tokenizer())
                actual = engine.forward(ids, logits="all").logits
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
                self.assertEqual(actual.dtype, np.float32)

    def test_cache_lens_and_patching(self):
        engine = tiny_engine()
        ids = [4, 8, 15, 16, 23]
        full = engine.forward(ids, collect=True, logits="all")
        self.assertEqual(full.states.shape, (3, 5, 16))
        np.testing.assert_allclose(engine.unembed(full.states[-1]), full.logits, rtol=1e-5)
        cache = Cache(engine.n_layers)
        engine.forward(ids[:3], cache=cache)
        step = engine.forward(ids[3:], cache=cache, logits="all").logits
        np.testing.assert_allclose(step, full.logits[3:], rtol=1e-4, atol=1e-5)
        same = engine.forward(ids, patches={0: {2: (engine.embed[15], "replace")}}, logits="all")
        np.testing.assert_allclose(same.logits, full.logits, rtol=1e-5)
        patched = engine.forward(ids, collect=True, patches={1: {2: (np.ones(16, np.float32), "replace")}})
        np.testing.assert_allclose(patched.states[:, :2], full.states[:, :2])
        self.assertFalse(np.allclose(patched.states[2, 2:], full.states[2, 2:]))

    def test_generation_is_deterministic_and_consistent(self):
        engine = tiny_engine()
        steps = engine.generate([4, 8], 4, stop_ids=())
        self.assertEqual(steps, engine.generate([4, 8], 4, stop_ids=()))
        first = log_softmax(engine.forward([4, 8]).logits.astype(np.float64))
        self.assertEqual(steps[0]["id"], int(first.argmax()))
        self.assertAlmostEqual(steps[0]["logprob"], float(first.max()), places=5)
        self.assertEqual(len(engine.generate([4, 8], 4, temperature=1.0, seed=1, stop_ids=())), 4)
        with self.assertRaises(ValueError):
            engine.forward([99])

    def test_rejects_unsupported_checkpoints(self):
        config, tensors = tiny_tensors(False)
        for change in ({"model_type": "gpt2"}, {"rope_scaling": {"rope_type": "llama3"}},
                       {"num_key_value_heads": 3}):
            with self.subTest(change=change), self.assertRaises(weights.ModelError):
                Engine({**config, **change}, dict(tensors), char_tokenizer())
        del tensors["model.layers.1.mlp.up_proj.weight"]
        with self.assertRaises(weights.ModelError):
            Engine(config, tensors, char_tokenizer())


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class LensAndCommunicationTests(unittest.TestCase):
    def setUp(self):
        self.engine = tiny_engine()

    def test_layer_transcript_and_profile(self):
        result = lens.layer_transcript(self.engine, "hello world", top_k=2)
        self.assertEqual(len(result["layers"]), 3)
        final = result["layers"][-1]["positions"]
        self.assertTrue(all(entry["kl_to_final_bits"] == 0 for entry in final))
        self.assertTrue(all(0 <= c <= 2 for c in result["convergence_layer"]))
        profile = lens.layer_profile(self.engine, "hello world")
        self.assertEqual(profile["layers"][0]["current_token_median_rank"], 1)
        self.assertGreaterEqual(profile["summary"]["identity_until_layer"], 0)
        self.assertIn("converges at layer", lens.render_transcript(result))
        self.assertIn("readable from layer", lens.render_profile(profile))

    def test_padded_embedding_rows_are_never_predicted(self):
        # Qwen checkpoints have more embedding rows than tokenizer entries.
        engine = tiny_engine(padding=9)
        size = engine.tokenizer.size
        result = lens.layer_transcript(engine, "hello world")
        layer0 = result["layers"][0]["positions"]
        self.assertTrue(all(math.isfinite(p["entropy_bits"]) for p in layer0))
        self.assertGreater(max(p["kl_to_final_bits"] for p in layer0), 0)
        json.dumps(lens.layer_profile(engine, "hello world"), allow_nan=False)
        steps = engine.generate([4, 8], 6, temperature=1.0, seed=3, stop_ids=())
        self.assertTrue(all(t["id"] < size for s in steps for t in s["top"]))

    def test_packet_round_trip_and_fingerprint_guard(self):
        encoded = communicate.encode(self.engine, "the cat", layer=0)
        decoded = communicate.decode(self.engine, encoded["compact"], verbal=True)
        self.assertEqual(decoded["readings"]["identity"], "the cat")
        self.assertEqual(len(decoded["readings"]["verbalized"]), 7)
        self.assertIn("identity reading", communicate.render_decode(decoded))
        other = tiny_engine(fingerprint="1" * 64)
        with self.assertRaises(communicate.PacketMismatch):
            communicate.decode(other, encoded["packet"])
        self.assertFalse(communicate.decode(other, encoded["packet"], verbal=False,
                                            allow_mismatch=True)["fingerprint_match"])

    def test_expression_parser(self):
        self.assertEqual(communicate.parse_expression('king - man + 0.5*"new york" + 2 woman*3'),
                         [(1.0, "king"), (-1.0, "man"), (0.5, "new york"), (6.0, "woman")])
        self.assertEqual(communicate.parse_expression("-sad"), [(-1.0, "sad")])
        for bad in ("", "king man", "king +", "2 *", "a + __import__('os')(", "+".join("a" * 17),
                    "1e5 king", "100000*king", "1" * 400 + " king"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                communicate.parse_expression(bad)

    def test_compose_and_inject(self):
        result = communicate.compose(self.engine, "a - b + c", 0, into="the {} is", max_new_tokens=3)
        e = self.engine.embed
        ids = [self.engine.tokenizer.encode(" " + w, special=False) for w in "abc"]
        expected = e[ids[0]].mean(0) - e[ids[1]].mean(0) + e[ids[2]].mean(0)
        unit = expected / np.linalg.norm(expected)
        best = int(np.argmax(self.engine.unit_embeddings() @ unit))
        self.assertEqual(result["nearest_including_inputs"][0]["id"], best)
        self.assertLessEqual({"with_vector", "without_vector"}, set(result["injection"]))
        self.assertIn("Injected into", communicate.render_compose(result))
        with self.assertRaises(ValueError):
            communicate.inject(self.engine, expected, 0, "no placeholder")
        deeper = communicate.compose(self.engine, "cat", 2, verbal=False)
        self.assertEqual(deeper["layer"], 2)


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class WeightsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write_safetensors(self, path, tensors):
        header, blobs, offset = {}, [], 0
        for name, (dtype, shape, data) in tensors.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
        raw = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))

    def test_reads_f32_f16_bf16_and_rejects_bad_offsets(self):
        values = np.array([1.5, -2.0, 0.25, 3.0], dtype=np.float32)
        bf16 = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
        path = self.root / "model.safetensors"
        self.write_safetensors(path, {
            "a": ("F32", [2, 2], values.astype("<f4").tobytes()),
            "b": ("F16", [4], values.astype("<f2").tobytes()),
            "c": ("BF16", [4], bf16),
        })
        tensors = weights.read_safetensors(path)
        np.testing.assert_array_equal(tensors["a"], values.reshape(2, 2))
        np.testing.assert_array_equal(tensors["b"], values)
        np.testing.assert_array_equal(tensors["c"], values)
        self.write_safetensors(path, {"a": ("F32", [3], values.astype("<f4").tobytes())})
        with self.assertRaises(weights.ModelError):
            weights.read_safetensors(path)

    def test_download_verifies_caches_and_keeps_token_off_cdn(self):
        config = b'{"model_type": "llama"}'
        tokenizer = b'{"model": {}}'
        model = b"pretend weights"
        blobs = {"config.json": config, "tokenizer.json": tokenizer, "model.safetensors": model}
        commit = "c" * 40
        cdn = Recorder(lambda m, p, b: (200, {}, blobs[p.rsplit("/", 1)[1]]))
        self.addCleanup(cdn.close)
        tamper = {"enabled": False}

        def hub_route(method, path, body):
            if path == "/api/models/org/tiny/revision/main":
                listing = [{"rfilename": n} for n in blobs]
                return 200, {}, json.dumps({"sha": commit, "siblings": listing}).encode()
            name = path.rsplit("/", 1)[1]
            if path.startswith(f"/org/tiny/resolve/{commit}/"):
                data = blobs[name]
                if name == "model.safetensors":
                    digest = hashlib.sha256(b"different" if tamper["enabled"] else data).hexdigest()
                    return 302, {"Location": f"{cdn.url}/blob/{name}", "X-Linked-ETag": f'"{digest}"',
                                 "X-Linked-Size": str(len(data))}, b""
                digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
                return 307, {"Location": f"/cache/{name}", "X-Linked-ETag": f'"{digest}"',
                             "X-Linked-Size": str(len(data))}, b""
            if path.startswith("/cache/"):
                return 200, {}, blobs[name]
            return 404, {}, b""

        hub = Recorder(hub_route)
        self.addCleanup(hub.close)
        environment = {"HF_ENDPOINT": hub.url, "NEURALESE_CACHE": str(self.root / "cache"),
                       "HF_TOKEN": "hf_secret"}
        with mock.patch.dict(os.environ, environment):
            files = weights.resolve("org/tiny")
            self.assertEqual(files.revision, commit)
            self.assertEqual((files.directory / "model.safetensors").read_bytes(), model)
            manifest = json.loads((files.directory / "manifest.json").read_text())
            self.assertEqual(manifest["files"]["model.safetensors"]["verified"], "sha256")
            self.assertEqual(manifest["files"]["config.json"]["verified"], "git-sha1")
            self.assertTrue(all(h.get("Authorization") == "Bearer hf_secret" for _, _, h, _ in hub.requests))
            self.assertTrue(cdn.requests and all("Authorization" not in h for _, _, h, _ in cdn.requests))
            count = len(hub.requests)
            self.assertEqual(weights.resolve("org/tiny", offline=True), files)
            self.assertEqual(weights.resolve("org/tiny"), files)
            self.assertEqual(len(hub.requests), count)
            tamper["enabled"] = True
            with mock.patch.dict(os.environ, {"NEURALESE_CACHE": str(self.root / "fresh")}):
                with self.assertRaisesRegex(weights.ModelError, "SHA-256 mismatch"):
                    weights.resolve("org/tiny")
            leftovers = list((self.root / "fresh").rglob("*.safetensors")) + list(
                (self.root / "fresh").rglob(".part-*"))
            self.assertEqual(leftovers, [])
        for bad in ("../etc", "org/name/extra", "org/..", "C:"):
            with self.subTest(bad=bad), self.assertRaises(weights.ModelError):
                weights.resolve(bad)


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class LabServerTests(unittest.TestCase):
    token = "lab-test-token-with-sufficient-length"

    @classmethod
    def setUpClass(cls):
        cls.upstream = Recorder(lambda m, p, b: (200, {}, json.dumps(SAMPLE).encode()))
        upstream = {"base_url": cls.upstream.url + "/v1", "style": "openai-chat",
                    "model": "tiny-upstream", "api_key": None}
        cls.servers = [make_server(LabService(tiny_engine(), upstream), cls.token, 0),
                       make_server(LabService(None, None), cls.token, 0)]
        cls.threads = [threading.Thread(target=s.serve_forever) for s in cls.servers]
        for thread in cls.threads:
            thread.start()

    @classmethod
    def tearDownClass(cls):
        for server, thread in zip(cls.servers, cls.threads):
            server.shutdown()
            server.server_close()
            thread.join()
        cls.upstream.close()

    def request(self, method, path, body=None, headers=None, server=0, token=True):
        port = self.servers[server].server_port
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        self.addCleanup(connection.close)
        combined = {"Content-Type": "application/json"}
        if token:
            combined["Authorization"] = f"Bearer {self.token}"
        combined.update(headers or {})
        data = json.dumps(body).encode() if body is not None else None
        connection.request(method, path, data, combined)
        response = connection.getresponse()
        return response.status, json.loads(response.read() or b"null")

    def test_actions(self):
        status, info = self.request("GET", "/api/lab/info")
        self.assertEqual((status, info["local_model"]["model"]), (200, "tiny"))
        status, result = self.request("POST", "/api/lab/fetch", {"prompt": "hi", "max_tokens": 3})
        self.assertEqual((status, result["text"]), (200, "The sky is"))
        self.assertEqual(json.loads(self.upstream.requests[-1][3])["model"], "tiny-upstream")
        status, result = self.request("POST", "/api/lab/parse", {"response": SAMPLE})
        self.assertEqual((status, result["summary"]["tokens"]), (200, 3))
        for action, body in (("lens", {"text": "hello"}), ("profile", {"text": "hello"}),
                             ("talk", {"prompt": "hello", "max_tokens": 2, "lens": True}),
                             ("compose", {"expression": "a + b", "into": "the {}"})):
            with self.subTest(action=action):
                self.assertEqual(self.request("POST", f"/api/lab/{action}", body)[0], 200)
        status, encoded = self.request("POST", "/api/lab/encode", {"text": "the cat", "layer": 0})
        self.assertEqual(status, 200)
        status, decoded = self.request("POST", "/api/lab/decode", {"packet": encoded["compact"]})
        self.assertEqual((status, decoded["readings"]["identity"]), (200, "the cat"))
        status, decoded = self.request("POST", "/api/lab/decode", {"packet": encoded["packet"]})
        self.assertEqual(status, 200)
        mismatched = {**encoded["packet"], "fingerprint": "f" * 64}
        self.assertEqual(self.request("POST", "/api/lab/decode", {"packet": mismatched})[0], 409)
        unsigned = {k: v for k, v in encoded["packet"].items() if k != "fingerprint"}
        self.assertEqual(self.request("POST", "/api/lab/decode", {"packet": unsigned})[0], 409)
        for action, body in (("lens", {"text": "hello", "top_k": None}),
                             ("talk", {"prompt": "hi", "max_tokens": None, "temperature": None}),
                             ("compose", {"expression": "a", "into": "the {}", "max_tokens": None})):
            with self.subTest(null_field=action):
                self.assertEqual(self.request("POST", f"/api/lab/{action}", body)[0], 200)
        status, result = self.request("POST", "/api/lab/parse", {"response": {"logprobs": [
            {"token": "a", "logprob": -800, "top_logprobs": [{"token": "b", "logprob": -1.7e308}]}]}})
        self.assertEqual((status, result["summary"]["perplexity"]), (200, None))

    def test_security_and_errors(self):
        self.assertEqual(self.request("GET", "/api/lab/info", token=False)[0], 401)
        for headers in ({"Host": "evil.example"}, {"Origin": "https://evil.example"}):
            self.assertEqual(self.request("GET", "/api/lab/info", headers=headers)[0], 403)
        self.assertEqual(self.request("POST", "/api/lab/lens", {"text": "x"},
                                      headers={"Content-Type": "text/plain"})[0], 415)
        for path, body, expected in (
            ("/api/lab/unknown", {}, 404), ("/api/lab/lens", {"text": ""}, 400),
            ("/api/lab/lens", {"text": "x", "extra": 1}, 400),
            ("/api/lab/encode", {"text": "x", "layer": 99}, 400),
            ("/api/lab/talk", {"prompt": "x", "chat": True}, 400),
            ("/api/lab/compose", {"expression": "100000000000000000000*a"}, 400),
            ("/api/lab/parse", {"response": {"logprobs": [{"token": "a", "logprob": -10**400}]}}, 400),
        ):
            with self.subTest(path=path, body=body):
                self.assertEqual(self.request("POST", path, body)[0], expected)
        self.assertEqual(self.request("POST", "/api/lab/lens", {"text": "x"}, server=1)[0], 503)
        self.assertEqual(self.request("POST", "/api/lab/fetch", {"prompt": "x"}, server=1)[0], 503)
        connection = http.client.HTTPConnection("127.0.0.1", self.servers[0].server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", "/")
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertIn(b"Neuralese Lab", response.read())


if __name__ == "__main__":
    unittest.main()
