"""The website: its build, its links, and agreement between the JavaScript and Python cores.

The parity tests run site/assets/js/neuralese.js in Node.js and compare it with
neuralese/lab/transcript.py and client.py on the same inputs. They are skipped when Node
is not installed, unless NEURALESE_REQUIRE_NODE=1 (set in CI), which makes them required.
"""

import importlib.util
import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from neuralese.analysis import InvalidMessage, parse_json
from neuralese.lab import client, transcript

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
CORE = SITE / "assets" / "js" / "neuralese.js"
VIEWS = SITE / "assets" / "js" / "views.js"
NODE = shutil.which("node")
REQUIRE_NODE = os.environ.get("NEURALESE_REQUIRE_NODE") == "1"

HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const context = { TextDecoder, TextEncoder, URL, AbortController, setTimeout, clearTimeout, Response };
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context, { filename: 'neuralese.js' });
// Just enough of a DOM for the views, which only create elements and set attributes.
const node = () => ({ style: {}, setAttribute() {}, append() {} });
context.document = { createElement: node, createElementNS: node };
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context, { filename: 'views.js' });
const core = context.NeuraleseCore;
async function run(item) {
  if (item.kind === 'constants') {
    const names = ['FETCH_FORMAT', 'SENTINEL_LOGPROB', 'STYLES', 'DEFAULT_BASE_URLS', 'DEFAULT_MODEL',
      'MAX_RESPONSE_BYTES', 'MAX_STEPS', 'MAX_ALTERNATIVES', 'MAX_DEPTH'];
    return Object.fromEntries(names.map(name => [name, core[name]]));
  }
  if (item.kind === 'transcript') {
    const result = core.analyze(core.normalize(core.parseJson(item.text)));
    return { result, superposition: core.superposition(result.steps) };
  }
  if (item.kind === 'roundtrip') return core.stringify(core.parseJson(item.text), item.indent);
  if (item.kind === 'profile') {
    context.input = item.text;
    // The timeout turns a chart that never finishes drawing into a failure instead of a hang.
    return vm.runInContext('Boolean(NeuraleseViews.profileView(NeuraleseCore.interpret(NeuraleseCore.parseJson(input)).profile))',
      context, { timeout: 2000 });
  }
  if (item.kind === 'request') return core.buildRequest(item.style, item.model, item.prompt, item.options);
  if (item.kind === 'interpret') {
    const result = core.interpret(core.parseJson(item.text));
    return { kind: result.kind, computed: result.computed, layers: Boolean(result.layerTranscript) };
  }
  if (item.kind === 'fetch') {
    const calls = [];
    const fetchImpl = async (url, init) => {
      calls.push({ url, headers: init.headers, redirect: init.redirect, credentials: init.credentials,
        space: init.targetAddressSpace || null, body: JSON.parse(init.body) });
      return new Response(item.reply, { status: item.status || 200 });
    };
    const envelope = await core.fetchEvidence(item.base, item.style, item.path, item.body,
      { apiKey: item.key || null, keyHeader: item.header, fetchImpl });
    return { envelope, calls };
  }
  throw new Error('unknown case ' + item.kind);
}
(async () => {
  const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
  const results = [];
  for (const item of cases) {
    try {
      results.push({ ok: true, value: await run(item) });
    } catch (error) {
      results.push({ ok: false, error: error.name, message: error.message });
    }
  }
  // The core's own writer keeps large integers exact on the way back to Python.
  process.stdout.write(core.stringify(results));
})();
"""


def load_build():
    spec = importlib.util.spec_from_file_location("site_build", SITE / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chat(steps, model="tiny"):
    content = [{"token": token, "logprob": logprob, "bytes": list(token.encode()),
                "top_logprobs": [{"token": t, "logprob": lp} for t, lp in alternatives]}
               for token, logprob, alternatives in steps]
    return {"model": model, "choices": [{"logprobs": {"content": content}}]}


SAMPLE = chat([
    ("The", math.log(0.5), [("The", math.log(0.5)), ("A", math.log(0.25))]),
    (" sky", math.log(0.9), [(" sky", math.log(0.9)), (" sea", math.log(0.05))]),
    (" is", math.log(0.2), [(" was", math.log(0.6)), (" is", math.log(0.2))]),
])


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls, self.csp = [], None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name in ("href", "src"):
            if attrs.get(name):
                self.urls.append((tag, attrs[name], attrs.get("rel")))
        if tag == "meta" and attrs.get("http-equiv") == "Content-Security-Policy":
            self.csp = attrs.get("content")


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = load_build()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "site"
        cls.site = cls.build.build(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pages_are_self_contained_and_local_links_resolve(self):
        pages = sorted(self.out.glob("*.html"))
        self.assertEqual([page.name for page in pages],
                 ["dictionary.html", "index.html", "playground.html", "reconstruction.html"])
        for page in pages:
            parser = Links()
            parser.feed(page.read_text(encoding="utf-8"))
            with self.subTest(page=page.name):
                self.assertIn("script-src 'self'", parser.csp or "")
                self.assertNotIn("unsafe", parser.csp)
                for tag, url, rel in parser.urls:
                    parts = urlsplit(url)
                    if parts.scheme or url.startswith("#"):
                        loads = tag in ("script", "img") or (tag == "link" and rel in ("stylesheet", "icon"))
                        self.assertFalse(loads, f"{page.name} loads {url} from another origin")
                        continue
                    target = self.out / parts.path
                    if parts.path in ("", "./") or parts.path.endswith("/"):
                        target = target / "index.html"
                    self.assertTrue(target.exists(), f"{page.name} links to missing {url}")

    def test_scripts_find_their_data(self):
        data = self.site["data"]
        self.assertEqual(sorted(data), ["atlas", "derived_concepts", "dictionary", "dictionary_experiment",
                        "hidden_card", "injection_control", "linear_readouts", "open_reconstruction", "packet_reuse",
                        "use_calibration", "written_calibration"])
        for key, experiment in (("hidden_card", "EXP-007-hidden-card"),
                    ("open_reconstruction", "EXP-009-open-reconstruction"),
                    ("derived_concepts", "EXP-010-derived-concepts"),
                    ("packet_reuse", "EXP-011-packet-reuse"),
                        ("use_calibration", "EXP-012-use-calibration"),
                        ("injection_control", "EXP-013-injection-control")):
            replay, = data[key]
            self.assertEqual((self.out / replay).read_bytes(),
                     (ROOT / "experiments" / experiment / "results.json").read_bytes())
        freeze, = data["written_calibration"]
        self.assertEqual((self.out / freeze).read_bytes(),
                         (ROOT / "experiments" / "EXP-012-use-calibration" / "calibration.json").read_bytes())
        self.assertNotIn(b"NL1:", (self.out / "data" / "site.json").read_bytes())
        for path in [*(p for paths in data.values() for p in paths), "data/site.json", "examples/index.json"]:
            self.assertTrue((self.out / path).is_file(), path)
        self.assertEqual(len(data["atlas"]), len(list((ROOT / "experiments" / "EXP-004-atlas").glob("*.json"))))
        index = json.loads((self.out / "examples" / "index.json").read_text(encoding="utf-8"))
        files = [example["file"] for example in index["examples"]]
        self.assertIn("ollama-chat-grass.json", files)  # The home page demo.
        for name in files:
            self.assertTrue((self.out / "examples" / name).is_file(), name)
        for image in ("neuralese-lab-talk.png", "neuralese-lab-communicate.png", "neuralese-lab-fetch.png"):
            self.assertTrue((self.out / "assets" / "screenshots" / image).is_file(), image)

    def test_listener_comparison_excludes_raw_trials_and_packets(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "test.json"
            protocol = {"models": {"test": {"model": "fixture"}}}
            scores = {"selected": "instruction", "passed": False}
            source.write_text(json.dumps({"provenance": {"protocol": protocol}, "summary": scores,
                                          "replay": {"test": {"messages": ["synthetic"]}}}), encoding="utf-8")
            with patch.object(self.build, "CALIBRATION", source):
                site = self.build.build(Path(directory) / "preview")
            self.assertEqual(site["listener_calibration"], {"summary": scores, "protocol": protocol})
            trials = [{"top_id": 1, "target_id": 2, "top_token": " missed"},
                      {"top_id": 3, "target_id": 3, "top_token": " correct"}]
            probe = {"test": {"instruction": {"scores": {"text": []}, "reversed": ["fixture"],
                                               "full_vocabulary": {"scores": {"correct": 1}, "trials": trials}}}}
            source.with_name("order.json").write_text(json.dumps({"models": probe}), encoding="utf-8")
            with patch.object(self.build, "CALIBRATION", source):
                site = self.build.build(Path(directory) / "preview")
            self.assertEqual(site["listener_calibration"]["order"]["test"]["instruction"],
                             {"text": [], "vocabulary": {"correct": 1},
                              "common_miss": {"token": " missed", "count": 1}})

    def test_findings_and_problems_come_from_their_indexes(self):
        def rows(path, prefix):
            return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(prefix)]

        findings, problems = self.site["findings"], self.site["problems"]
        self.assertEqual(len(findings), len(rows(ROOT / "findings" / "README.md", "| [F-")))
        self.assertEqual(len(problems), len(rows(ROOT / "problems" / "README.md", "| [P-")))
        for finding in findings:
            self.assertIn(finding["level"], range(5))
            for path in [finding["path"], *(e["path"] for e in finding["experiments"])]:
                self.assertTrue((ROOT / path).is_file(), path)
        for problem in problems:
            self.assertTrue((ROOT / problem["path"]).is_file(), problem["path"])
        self.assertTrue(any(problem["good_first"] for problem in problems))

    def test_never_deletes_a_folder_it_did_not_create(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = Path(tmp) / "keep.txt"
            keep.write_text("mine", encoding="utf-8")
            with self.assertRaises(SystemExit):
                self.build.build(tmp)
            self.assertTrue(keep.exists())
        for target in (ROOT, SITE, SITE / "out"):
            with self.assertRaises(SystemExit):
                self.build.build(target)
        self.build.build(self.out)  # Rebuilding its own output is allowed.
        self.assertTrue((self.out / "index.html").is_file())


def same(test, ours, theirs, where="$"):
    if isinstance(ours, bool) or isinstance(theirs, bool) or ours is None or theirs is None:
        test.assertEqual(ours, theirs, where)
    elif isinstance(ours, (int, float)) and isinstance(theirs, (int, float)):
        test.assertTrue(math.isclose(ours, theirs, rel_tol=1e-9, abs_tol=1e-12), f"{where}: {ours} != {theirs}")
    elif isinstance(ours, dict) and isinstance(theirs, dict):
        test.assertEqual(sorted(ours), sorted(theirs), where)
        for key in ours:
            same(test, ours[key], theirs[key], f"{where}.{key}")
    elif isinstance(ours, list) and isinstance(theirs, list):
        test.assertEqual(len(ours), len(theirs), where)
        for index, (a, b) in enumerate(zip(ours, theirs)):
            same(test, a, b, f"{where}[{index}]")
    else:
        test.assertEqual(ours, theirs, where)


@unittest.skipUnless(NODE or REQUIRE_NODE, "Node.js is not installed")
class CoreParityTests(unittest.TestCase):
    def node(self, cases):
        if not NODE:
            self.fail("NEURALESE_REQUIRE_NODE=1 but node was not found")
        completed = subprocess.run([NODE, "-e", HARNESS, str(CORE), str(VIEWS)], input=json.dumps(cases),
                                   capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        results = json.loads(completed.stdout)
        self.assertEqual(len(results), len(cases))
        return results

    def test_constants_match(self):
        [result] = self.node([{"kind": "constants"}])
        same(self, result["value"], {
            "FETCH_FORMAT": transcript.FETCH_FORMAT, "SENTINEL_LOGPROB": transcript.SENTINEL_LOGPROB,
            "STYLES": list(client.STYLES), "DEFAULT_BASE_URLS": client.DEFAULT_BASE_URLS,
            "DEFAULT_MODEL": client.DEFAULT_MODEL, "MAX_RESPONSE_BYTES": client.MAX_RESPONSE_BYTES,
            "MAX_STEPS": transcript.MAX_STEPS, "MAX_ALTERNATIVES": transcript.MAX_ALTERNATIVES, "MAX_DEPTH": 64,
        })

    def test_transcripts_and_rejections_match(self):
        documents = [
            SAMPLE,
            chat([("A", math.log(0.5), [("A", math.log(0.5))]),
                  ("zebra", transcript.SENTINEL_LOGPROB, [("B", math.log(0.4))])]),
            {"logprobs": [{"token": "caf", "logprob": -0.1, "bytes": [99, 97, 102]},
                          {"token": "\\xc3", "logprob": -0.1, "bytes": [195]},
                          {"token": "\\xa9", "logprob": -0.1, "bytes": [169]}]},
            {"choices": [{"text": " x", "logprobs": {"tokens": ["Hi", " x", " y"], "token_logprobs": [None, -0.5, -2.0],
                                                     "top_logprobs": [None, {" x": -0.5, " y": -1.5}, {}]}}]},
            {"choices": [{"logprobs": {"tokens": ["a"], "token_logprobs": [-0.1]}}]},
            {"format": transcript.FETCH_FORMAT, "request": {"style": "openai-chat"}, "response": SAMPLE},
            {"logprobs": [{"token": "a", "logprob": -800.0,
                           "top_logprobs": [{"token": "b", "logprob": -0.1}, {"token": "c", "logprob": -1.7e308}]}]},
            {"logprobs": [{"token": "x", "logprob": -1.0, "top_logprobs": [
                {"token": "x", "logprob": -1.0}, {"token": "y", "logprob": -1.0}, {"token": "z", "logprob": -0.5}]}]},
            {"logprobs": [{"token": "\n", "logprob": -0.7, "top_logprobs": [
                {"token": "\n", "logprob": -0.7}, {"token": "\"|{", "logprob": -0.9}]}]},
            # Tied alternatives keep the server's order, even for keys JavaScript would sort first.
            {"choices": [{"logprobs": {"tokens": ["2", "10"], "token_logprobs": [-0.693, -1.0], "top_logprobs": [
                {"2": -0.693, "1": -0.693}, {"b": -1.0, "10": -1.0, "a": -0.5, "2": -1.0}]}}]},
            # Integers are exact, as in Python, up to its 4300-digit limit.
            {"format": transcript.FETCH_FORMAT, "request": {"seed": 2 ** 64 + 1},
             "response": {"usage": {"total": 10 ** 4299},
                          "logprobs": [{"token": "a", "logprob": -12345678901234567891}]}},
            # Rejected by both.
            {"choices": [{"message": {"content": "hi"}}]},
            {"choices": []},
            {"logprobs": [{"token": "a", "logprob": 0.5}]},
            {"logprobs": [{"token": "a", "logprob": -1, "bytes": [256]}]},
            {"logprobs": [{"token": "a", "logprob": -1, "bytes": [65.0]}]},
            {"logprobs": [{"token": "a", "logprob": -(10 ** 400)}]},
            {"logprobs": [{"token": 1, "logprob": -1}]},
            {"logprobs": [{"token": "a", "logprob": True}]},
            {"logprobs": []},
            {"unexpected": True},
            [],
        ]
        texts = [json.dumps(document) for document in documents] + [
            '{"logprobs": [{"token": "a", "logprob": -1e400}]}', '{"a": 1, "a": 2}', "NaN", "[1,]",
            '{"logprobs": [{"token": "a\u0001", "logprob": -1}]}', "[" * 65 + "]" * 65, '{"x": "\\q"}',
            '{"x": ' + "1" * 4301 + ', "logprobs": [{"token": "a", "logprob": -1}]}',
        ]
        texts += [(SITE / "examples" / name).read_text(encoding="utf-8")
                  for name in ("ollama-chat-grass.json", "ollama-generate-paris.json")]
        results = self.node([{"kind": "transcript", "text": text} for text in texts])
        accepted = 0
        for text, result in zip(texts, results):
            with self.subTest(text=text[:80]):
                try:
                    analyzed = transcript.analyze(transcript.normalize(parse_json(text)))
                except InvalidMessage:
                    self.assertFalse(result["ok"], result)
                    self.assertEqual(result["error"], "InvalidMessage")
                    continue
                self.assertTrue(result["ok"], result)
                accepted += 1
                expected = json.loads(json.dumps(analyzed))
                same(self, result["value"]["result"], expected)
                self.assertEqual(result["value"]["superposition"], transcript.superposition(analyzed["steps"]))
        self.assertEqual(accepted, 13)

    def test_parsed_json_is_written_back_like_python(self):
        def typed(value):
            if isinstance(value, dict):
                return {"object": [[key, typed(item)] for key, item in value.items()]}
            if isinstance(value, list):
                return {"array": [typed(item) for item in value]}
            return [type(value).__name__, value]

        text = ('{"b": 1, "10": [65.0, 1e16, -0.5, 7, 1E2, 2.5e-7], "2": {"__proto__": 12345678901234567891, '
                '"0": true, "x": null}, "big": -' + "9" * 400 + ', "s": "caf\\u00e9 \\ud83d\\ude00 \\"q\\"\\n", '
                '"e": {}, "l": [[]]}')
        results = self.node([{"kind": "roundtrip", "text": text, "indent": indent} for indent in (0, 2)])
        for result in results:
            self.assertTrue(result["ok"], result)
            self.assertEqual(typed(parse_json(result["value"])), typed(parse_json(text)))
        self.assertIn('\n  "b": 1,', results[1]["value"])

    def test_extreme_layer_profiles_still_render(self):
        row = {"layer": 0, "agrees_with_final": 1.0, "kl_to_final_bits": 0.0, "entropy_bits": 1.0,
               "norm_position_0": 10.0, "norm_other_positions": 5.0, "anisotropy": None,
               "current_token_median_rank": 1, "next_token_median_rank": None}
        extremes = [{"norm_position_0": 5e-324}, {"norm_position_0": 1.5e308}, {"kl_to_final_bits": 1e-20},
                    {"norm_position_0": 0.0, "norm_other_positions": None},
                    {"norm_position_0": 100.0, "norm_other_positions": 100.0}]
        texts = [(SITE / "examples" / "profile-eiffel.json").read_text(encoding="utf-8")] + [
            json.dumps({"evidence": "layer_profile", "model": "tiny", "tokens": [{"token": "a"}],
                        "layers": [{**row, **extreme}, {**row, **extreme, "layer": 1}]})
            for extreme in extremes]
        for text, result in zip(texts, self.node([{"kind": "profile", "text": text} for text in texts])):
            with self.subTest(text=text[:80]):
                self.assertEqual(result, {"ok": True, "value": True})

    def test_request_bodies_match(self):
        names = {"system": "system", "topLogprobs": "top_logprobs", "maxTokens": "max_tokens",
                 "temperature": "temperature", "seed": "seed"}
        cases = [
            ("openai-chat", "smollm2:135m", "In one word, what color is grass?", {}),
            ("openai-chat", "m", "Hi", {"system": "Be brief", "topLogprobs": 20, "maxTokens": 4096,
                                        "temperature": 2, "seed": 7}),
            ("ollama-generate", "smollm2:135m", "The capital of France is", {"maxTokens": 24, "temperature": 0.7, "seed": 0}),
            ("ollama-generate", "m", "Hi", {"system": "no"}),
            ("openai-chat", "m", "Hi", {"topLogprobs": 21}),
            ("openai-chat", "m", "Hi", {"maxTokens": 0}),
            ("openai-chat", "m", "Hi", {"temperature": 2.5}),
            ("openai-chat", "m", "   ", {}),
            ("openai-chat", "m" * 201, "Hi", {}),
            ("other-style", "m", "Hi", {}),
        ]
        results = self.node([{"kind": "request", "style": s, "model": m, "prompt": p, "options": o}
                             for s, m, p, o in cases])
        for (style, model, prompt, options), result in zip(cases, results):
            with self.subTest(style=style, options=options):
                try:
                    path, body = client.build_request(style, model, prompt,
                                                      **{names[k]: v for k, v in options.items()})
                except InvalidMessage:
                    self.assertFalse(result["ok"], result)
                    continue
                same(self, result["value"], {"path": path, "body": body})

    def test_browser_fetch_envelopes_and_refusals(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 3,
                "temperature": 0, "logprobs": True, "top_logprobs": 5}
        cases = [
            {"kind": "fetch", "base": "http://127.0.0.1:11434/v1/", "style": "openai-chat", "path": "/chat/completions",
             "body": body, "key": " sk-test ", "header": "authorization", "reply": json.dumps(SAMPLE)},
            {"kind": "fetch", "base": "https://example.openai.azure.com/openai/v1", "style": "openai-chat",
             "path": "/chat/completions", "body": body, "key": "k", "header": "api-key", "reply": json.dumps(SAMPLE)},
            {"kind": "fetch", "base": "http://example.com/v1", "style": "openai-chat", "path": "/chat/completions",
             "body": body, "key": "k", "header": "authorization", "reply": "{}"},
            {"kind": "fetch", "base": "ftp://example.com", "style": "openai-chat", "path": "/x", "body": body, "reply": "{}"},
            {"kind": "fetch", "base": "http://localhost:11434", "style": "ollama-generate", "path": "/api/generate",
             "body": body, "status": 500, "reply": '{"error":"model runner has unexpectedly stopped"}'},
            {"kind": "fetch", "base": "http://localhost:11434", "style": "ollama-generate", "path": "/api/generate",
             "body": body, "reply": "not json"},
        ]
        ok, azure, plain_http, ftp, crashed, garbage = self.node(cases)

        envelope = ok["value"]["envelope"]
        self.assertEqual(envelope["format"], transcript.FETCH_FORMAT)
        same(self, envelope["request"], {"url": "http://127.0.0.1:11434/v1/chat/completions",
                                         "style": "openai-chat", "body": body})
        same(self, envelope["response"], SAMPLE)
        self.assertNotIn("sk-test", json.dumps(envelope))
        # Evidence fetched in the browser reads exactly like evidence from neuralese-lab fetch.
        self.assertEqual(transcript.normalize(envelope)["text"], "The sky is")
        [call] = ok["value"]["calls"]
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual((call["redirect"], call["credentials"], call["space"]), ("manual", "omit", "loopback"))
        [call] = azure["value"]["calls"]
        self.assertEqual(call["headers"].get("api-key"), "k")
        self.assertNotIn("Authorization", call["headers"])
        self.assertIsNone(call["space"])

        for result, base, key in ((plain_http, "http://example.com/v1", "k"), (ftp, "ftp://example.com", None)):
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"], "InvalidMessage")
            with self.assertRaises(InvalidMessage):
                client.fetch(base, "openai-chat", "/chat/completions", body, api_key=key)
        self.assertEqual(crashed["error"], "FetchError")
        self.assertIn("returned HTTP 500", crashed["message"])
        self.assertIn("retrying usually works", crashed["message"])
        self.assertEqual(garbage["error"], "FetchError")
        self.assertIn("not valid JSON", garbage["message"])

    def test_lab_outputs_are_recognized(self):
        names = ["talk-france.json", "lens-eiffel.json", "profile-eiffel.json", "ollama-chat-grass.json"]
        texts = [(SITE / "examples" / name).read_text(encoding="utf-8") for name in names]
        broken = ['{"evidence": "layer_transcript", "tokens": [], "layers": []}',
                  '{"evidence": "probability_transcript", "steps": [{"token": "a", "p": 2}]}',
                  '{"evidence": "layer_profile", "layers": [{"layer": 0}]}']
        results = self.node([{"kind": "interpret", "text": text} for text in texts + broken])
        self.assertEqual([r["value"] for r in results[:4]], [
            {"kind": "probability", "computed": False, "layers": True},
            {"kind": "layer", "computed": False, "layers": True},
            {"kind": "profile", "computed": False, "layers": False},
            {"kind": "probability", "computed": True, "layers": False},
        ])
        for result in results[4:]:
            self.assertEqual(result["error"], "InvalidMessage", result)


if __name__ == "__main__":
    unittest.main()
