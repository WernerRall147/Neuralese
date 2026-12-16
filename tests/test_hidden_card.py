"""Exercise the hidden-card protocol without downloading weights."""

import importlib.util
import itertools
import math
import unittest
from pathlib import Path

from neuralese.lab import packet

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "EXP-007-hidden-card"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    spec = importlib.util.spec_from_file_location("hidden_card", EXPERIMENT / "run.py")
    game = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(game)
    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class HiddenCardTests(unittest.TestCase):
    def setUp(self):
        self.engine = word_engine()
        model = {"model": "tiny", "revision": None, "fingerprint": self.engine.fingerprint}
        self.protocol = {**model, "labels": ["sun", "sea", "fire", "water"], "layer": 1,
                         "speaker_prefix": "she said", "speaker_suffix": ". the word is",
                         "listener": "the word: {cards}. she said {{}}. the word is",
                         "placeholder": " x", "seed": 7, "dtype": "float16"}
        entries = []
        for word, depth in itertools.product(self.protocol["labels"], (0, 1)):
            token = game.behaviour.single_token(self.engine, word)
            packed = packet.pack([self.engine.embed[token]], model="tiny", layer=depth,
                                 fingerprint=self.engine.fingerprint)
            entries.append({"word": word, "layer": depth, "status": "validated",
                            "packet": packet.to_compact(packed)})
        self.document = {"model": model, "entries": entries}

    def test_wire_messages_and_balanced_trials(self):
        result = game.play(self.engine, self.protocol, self.document)
        self.assertEqual(result, game.play(self.engine, self.protocol, self.document))
        trials = result["trials"]
        self.assertEqual(len(trials), 12)
        self.assertEqual(len({trial["trace_id"] for trial in trials}), 12)
        for start in range(0, len(trials), 3):
            group = trials[start:start + 3]
            self.assertEqual({trial["target"] for trial in group}, {0, 1, 2})
            self.assertEqual(len({tuple(trial["cards"]) for trial in group}), 1)
        for messages in result["messages"].values():
            for channel in game.VECTORS:
                received = packet.load(messages[channel])
                self.assertNotIn("note", received)
                self.assertEqual(received["count"], 1)
                self.assertEqual(received["layer"], 0 if channel == "expected" else 1)
        for trial in trials:
            for channel in trial["channels"].values():
                self.assertAlmostEqual(sum(channel["p"]), 1)

    def test_substitution_kl_uses_packet_as_reference(self):
        result = game.play(self.engine, self.protocol, self.document)
        trials = result["trials"]
        uniform = []
        for start in range(0, len(trials), 3):
            group = trials[start:start + 3]
            english = {trial["target"]: trial["channels"]["text"]["p"] for trial in group}
            for trial in group:
                received = trial["channels"]["residual"]
                for position, distribution in english.items():
                    expected = sum(left * math.log2(left / right)
                                   for left, right in zip(received["p"], distribution))
                    self.assertAlmostEqual(received["kl_bits"][position], expected, places=12)
                    uniform.append(expected)
        scores = game.summarize(result)
        self.assertEqual(scores["scenes"], 4)
        self.assertEqual(scores["channels"]["blank"]["correct"], 4)
        self.assertAlmostEqual(scores["channels"]["residual"]["uniform_kl"], sum(uniform) / len(uniform))
        self.assertIn("12 trials", game.report({"summary": scores, "provenance": {}}))

    def test_incompatible_checkpoint_or_missing_references(self):
        with self.assertRaises(ValueError):
            game.play(self.engine, {**self.protocol, "fingerprint": "1" * 64}, self.document)
        self.document["entries"].pop()
        with self.assertRaises(ValueError):
            game.play(self.engine, self.protocol, self.document)
