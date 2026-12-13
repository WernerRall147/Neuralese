"""The Neuralese Dictionary: behavioural tests on a tiny model, and the committed dictionary."""

import contextlib
import importlib.util
import io
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from neuralese.lab import cli, dictionary

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ROOT / "dictionary" / "smollm2-135m.json"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

    from neuralese.lab import behaviour
    from neuralese.lab.engine import Engine, log_softmax

    try:
        from tests.test_lab import tiny_tensors
    except ImportError:  # unittest discover -s tests imports the module as test_lab
        from test_lab import tiny_tensors

# A word-level vocabulary, so that " sea" is one token as in a real BPE vocabulary.
VOCAB = ["<eos>", "x", " x", "the", " the", "she", " said", " word", " is", " was", " and", ":", ".",
         " sun", " sea", " fire", " water", " wet", " hot", " red", " blue", " cold", " big", " it"]
CARRIERS = ["the word", "she said the"]
TEMPLATES = ["the {} is", "she said the {} was", "the word: {}.", "the {} and the"]


def word_engine(fingerprint="0" * 64):
    pieces = re.compile(r" ?[a-z]+|[^\sa-z]")

    class WordTokenizer:
        size = len(VOCAB)

        def encode(self, text, special=True):
            return [VOCAB.index(p) for p in pieces.findall(text.lower()) if p in VOCAB]

        def decode(self, ids):
            return "".join(VOCAB[i] for i in ids)

        def token_id(self, text):
            return VOCAB.index(text) if text in VOCAB else None

    config, tensors = tiny_tensors(False)  # 31 embedding rows; only the first len(VOCAB) are used.
    return Engine(config, tensors, WordTokenizer(), name="tiny", fingerprint=fingerprint)


def tiny_document():
    return {
        "format": dictionary.FORMAT, "title": "Tiny dictionary",
        "model": {"model": "tiny", "revision": None, "fingerprint": "0" * 64},
        "protocol": {"name": dictionary.PROTOCOL, "carriers": CARRIERS, "templates": TEMPLATES,
                     "placeholder": " x", "controls": 4, "seed": 0, "z_threshold": 3.0,
                     "vocabulary": ["sun", "sea", "fire", "water"]},
        "entries": [],
    }


AGENT = {"name": "test agent", "kind": "agent"}


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class BehaviourTests(unittest.TestCase):
    def setUp(self):
        self.engine = word_engine()
        self.templates = behaviour.Templates(self.engine, TEMPLATES)

    def test_layer_zero_vector_behaves_exactly_like_the_written_word(self):
        token = behaviour.single_token(self.engine, "sea")
        states = behaviour.context_states(self.engine, token, CARRIERS)
        np.testing.assert_allclose(states[0], self.engine.embed[token], rtol=1e-6)
        written, injected = self.templates.written(token), self.templates.injected(states[0], 0)
        np.testing.assert_allclose(injected, written, atol=1e-9)
        self.assertAlmostEqual(behaviour.fidelity(written, injected, self.templates.baseline()), 1.0)
        vocabulary = behaviour.Vocabulary.compute(self.templates, ["sun", "sea", "fire"])
        decoded, _ = vocabulary.decode(injected)
        self.assertEqual(decoded[0]["word"], "sea")
        self.assertAlmostEqual(decoded[0]["kl_bits"], 0.0, places=5)
        self.assertEqual(vocabulary.rank(injected, "sea"), 1)
        self.assertEqual(vocabulary.rank(self.templates.written(behaviour.single_token(self.engine, "fire")),
                                         "fire"), 1)

    def test_cached_prefixes_match_a_full_forward(self):
        vector = np.random.default_rng(1).normal(0, 1, self.engine.d_model).astype(np.float32)
        injected = self.templates.injected(vector, 1)
        for index, template in enumerate(TEMPLATES):
            prefix, suffix = behaviour.split_template(template)
            before = self.engine.encode(prefix)
            ids = before + [self.templates.placeholder] + self.engine.tokenizer.encode(suffix, special=False)
            full = self.engine.forward(ids, patches={1: {len(before): (vector, "replace")}}).logits
            np.testing.assert_allclose(injected[index], log_softmax(full.astype(np.float64)), atol=1e-5)
        np.testing.assert_array_equal(self.templates.injected(vector, 1), injected)  # Caches are untouched.

    def test_metrics_and_controls(self):
        base = self.templates.baseline()
        self.assertEqual(behaviour.lift_bits(base, base, [3, 5]), 0.0)
        np.testing.assert_allclose(behaviour.set_logprob_bits(base, range(len(VOCAB))), 0.0, atol=1e-9)
        np.testing.assert_allclose(behaviour.kl_bits(base, base), 0.0, atol=1e-12)
        vector = np.arange(self.engine.d_model, dtype=np.float32)
        controls = behaviour.random_vectors(vector, 5, seed=3)
        np.testing.assert_allclose(np.linalg.norm(controls, axis=1), np.linalg.norm(vector), rtol=1e-5)
        np.testing.assert_array_equal(controls, behaviour.random_vectors(vector, 5, seed=3))
        self.assertFalse(np.allclose(controls[0], controls[1]))
        token = behaviour.single_token(self.engine, "fire")
        evidence = behaviour.evaluate(self.templates, self.engine.embed[token], 0, token,
                                      [behaviour.single_token(self.engine, "hot")], controls=4,
                                      word="fire", others={"fire": [18], "sea": [16]})
        self.assertAlmostEqual(evidence["lift_bits"], evidence["written_lift_bits"])
        self.assertEqual(evidence["controls"]["count"], 4)
        self.assertEqual(evidence["competitors"], 1)
        json.dumps(evidence, allow_nan=False)

    def test_a_vector_that_changes_nothing_is_never_specific(self):
        # After the last block the slot no longer reaches the final position: every lift is 0.
        vector = np.random.default_rng(2).normal(0, 1, self.engine.d_model)
        np.testing.assert_array_equal(self.templates.injected(vector, self.engine.n_layers),
                                      self.templates.baseline())
        self.assertEqual(behaviour.specificity_rank({"fire": 0.0, "sea": 0.0, "sun": 0.0}, "fire"), 3)
        self.assertEqual(behaviour.specificity_rank({"fire": 1.0, "sea": 0.5}, "fire"), 1)
        self.assertIsNone(behaviour.most_lifted({"fire": 0.0, "sea": 0.0}))
        self.assertEqual(behaviour.most_lifted({"fire": 0.0, "sea": 0.5}), "sea")

    def test_rejects_bad_templates_words_and_vectors(self):
        for bad in ("no slot", "{} first", "the {} and {}", "the{} is", "   {} is"):
            with self.subTest(template=bad), self.assertRaises(ValueError):
                behaviour.split_template(bad)
        for word in ("zebra", "sea sun", ""):
            with self.subTest(word=word), self.assertRaises(ValueError):
                behaviour.single_token(self.engine, word)
        for vector, layer in ((np.zeros(3), 1), (np.full(self.engine.d_model, np.nan), 1),
                              (np.zeros(self.engine.d_model), 3)):
            with self.assertRaises(ValueError):
                self.templates.injected(vector, layer)


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class DictionaryBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = word_engine()
        document = tiny_document()
        prepared = dictionary.prepare(cls.engine, document)
        meanings = {"sea": ["water", "wet"], "fire": ["hot", "red"]}
        for word, targets in meanings.items():
            for layer in (0, 2):
                entry = dictionary.build_entry(cls.engine, document, word, layer, gloss=f"the {word}",
                                               targets=targets, contributor=AGENT, prepared=prepared,
                                               competitors=meanings)
                document = dictionary.add(document, entry)
        cls.document, cls.prepared = document, prepared

    def test_entries_carry_their_evidence(self):
        entries = self.document["entries"]
        self.assertEqual([(e["layer"], e["word"]) for e in entries],
                         [(0, "fire"), (0, "sea"), (2, "fire"), (2, "sea")])
        for entry in dictionary.find(self.document, layer=0):
            evidence = entry["evidence"]
            self.assertEqual(evidence["fidelity"], 1.0)
            self.assertEqual((evidence["decoded_as"][0]["word"], evidence["decoded_rank"]), (entry["word"], 1))
            self.assertEqual(evidence["competitors"], 1)
        for entry in entries:
            self.assertEqual(entry["status"], dictionary.status_for(entry["evidence"], 3.0))
            self.assertEqual(len(dictionary.vector(entry)), self.engine.d_model)
        self.assertIn("fire", dictionary.render_list(self.document, entries))
        self.assertIn("NL1:", dictionary.render_entry(self.document, entries[0]))

    def test_save_load_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.json"
            dictionary.save(self.document, path)
            loaded = dictionary.load(path)
        self.assertEqual(loaded, self.document)
        results = [dictionary.verify_entry(self.engine, loaded, entry, self.prepared) for entry in loaded["entries"]]
        self.assertTrue(all(result["agrees"] for result in results), results)
        self.assertIn("4 of 4 entries reproduce", dictionary.render_verify(results))

    def test_validation_rejects_tampering(self):
        def changed(edit):
            document = json.loads(json.dumps(self.document))
            edit(document, document["entries"][0])
            return document

        other = word_engine(fingerprint="1" * 64)
        foreign = dictionary.build_entry(other, {**tiny_document(), "model": {
            "model": "tiny", "revision": None, "fingerprint": "1" * 64}}, "sun", 0, gloss="the sun",
            targets=["hot"], contributor=AGENT)
        cases = {
            "status": lambda d, e: e.update(status="validated" if e["status"] != "validated" else "failed"),
            "foreign packet": lambda d, e: e.update(packet=foreign["packet"]),
            "duplicate": lambda d, e: d["entries"].append(dict(e)),
            "unknown field": lambda d, e: e.update(source="me"),
            "not finite": lambda d, e: e["evidence"].update(fidelity=math.inf),
            "bad word": lambda d, e: e.update(word="1st"),
            "layer mismatch": lambda d, e: e.update(layer=e["layer"] + 1),
            "bad template": lambda d, e: d["protocol"]["templates"].append("no slot"),
            "contributor kind": lambda d, e: e["contributor"].update(kind="robot"),
        }
        for name, edit in cases.items():
            with self.subTest(name), self.assertRaises(dictionary.DictionaryError):
                dictionary.validate(changed(edit))
        with self.assertRaises(dictionary.DictionaryError):
            dictionary.prepare(other, self.document)  # Wrong weights for this dictionary.

    def test_command_line(self):
        def run(*argv):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    mock.patch.object(cli, "load_engine", return_value=self.engine):
                code = cli.main(["dictionary", *argv])
            return code, out.getvalue(), err.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "tiny.json")
            dictionary.save(tiny_document(), path)
            code, out, _ = run("add", "sea", "--layer", "1", "--targets", "water, wet", "--gloss", "the sea",
                               "--contributor", "tester", "--kind", "human", "--file", path)
            self.assertEqual(code, 0)
            self.assertIn("sea · layer 1 of tiny", out)
            self.assertEqual(dictionary.load(path)["entries"][0]["contributor"], {"name": "tester", "kind": "human"})
            code, out, _ = run("list", "--file", path)
            self.assertEqual(code, 0)
            self.assertIn("sea", out)
            code, out, _ = run("show", "sea", "--file", path, "--json")
            self.assertEqual(json.loads(out)[0]["word"], "sea")
            self.assertEqual(run("verify", "--file", path)[0], 0)
            code, _, err = run("show", "moon", "--file", path)
            self.assertEqual(code, 2)
            self.assertIn("Words: sea", err)
            code, _, err = run("add", "zebra", "--layer", "1", "--targets", "hot", "--gloss", "an animal",
                               "--contributor", "tester", "--kind", "human", "--file", path)
            self.assertEqual(code, 2)
            self.assertIn("single token", err)
            built = str(Path(tmp) / "built.json")
            dictionary.save(self.document, built)
            code, out, _ = run("say", "sea", "--layer", "0", "--into", "the {} is", "--file", built, "--json")
            said = json.loads(out)
            self.assertEqual(code, 0)
            self.assertEqual(said["with_vector"], said["written_word"])  # Layer 0: the word's own embedding.
            code, _, err = run("say", "sea", "--into", "the {} is", "--file", built)
            self.assertEqual(code, 2)
            self.assertIn("--layer", err)


@unittest.skipUnless(COMMITTED.is_file(), "the dictionary has not been built yet")
class CommittedDictionaryTests(unittest.TestCase):
    """The published dictionary must stay valid; this needs only the standard library."""

    def test_committed_dictionary_is_valid_and_listable(self):
        document = dictionary.load(COMMITTED)
        self.assertEqual(document["model"]["model"], "HuggingFaceTB/SmolLM2-135M-Instruct")
        self.assertRegex(document["model"]["revision"], r"^[0-9a-f]{40}$")
        words = {entry["word"] for entry in document["entries"]}
        self.assertTrue(words and words <= set(document["protocol"]["vocabulary"]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["dictionary", "list", "--file", str(COMMITTED)]), 0)
        self.assertIn(f"{len(document['entries'])} of {len(document['entries'])} entries", out.getvalue())


if __name__ == "__main__":
    unittest.main()
