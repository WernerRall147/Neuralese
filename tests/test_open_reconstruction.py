"""Offline checks for the open-vocabulary experiment."""

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-009-open-reconstruction"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    spec = importlib.util.spec_from_file_location("open_reconstruction", HERE / "run.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    import numpy as np

    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class ReconstructionTests(unittest.TestCase):
    def test_first_complete_word_only(self):
        for text, ended, word in [(' "Sea"', False, 'sea'), (' sea', False, None),
                                  (' sea', True, 'sea'), ('\nsea.', True, None),
                                  (' blue\nsea', False, 'blue'), (' seaweed.', False, 'seaweed')]:
            with self.subTest(text=text, ended=ended):
                self.assertEqual(study.first_word(text, ended), word)

    def test_receiver_ranks_all_tokens_and_uses_the_packet(self):
        engine = word_engine()
        token = study.behaviour.single_token(engine, "sea")
        slot = study.behaviour.single_token(engine, "x")
        prompt = "the {} is"
        written, _ = study.receive(engine, prompt, token, 4)
        packed = study.packet.pack([engine.embed[token]], model=engine.name, fingerprint=engine.fingerprint,
                                   layer=0, dtype="float32")
        wire = study.packet.to_compact(packed)
        response = study.receive(engine, prompt, slot, 4, wire)
        np.testing.assert_allclose(response[0], written, atol=1e-9)
        self.assertEqual(len(response[0]), engine.output_size)
        self.assertEqual(response[1]["top_id"], int(written.argmax()))
        self.assertAlmostEqual(study.score(response, token, written)["kl_bits"], 0)
        with self.assertRaises(ValueError):
            study.receive(word_engine("f" * 64), prompt, slot, 4, wire)

    def test_expectation_includes_nonlabel_tokens_and_excludes_padding(self):
        engine = word_engine()
        token = study.behaviour.single_token(engine, "sea")
        messages = study.send(engine, "she said {}. the word is", token, 1, "float32", 9)
        self.assertEqual(set(messages), set(study.VECTORS))
        output = engine.forward(engine.encode("she said sea. the word is"), collect=True)
        probabilities = np.exp(study.log_softmax(output.logits.astype(np.float64)))
        expected = sum(prob * engine.embed[index] for index, prob in enumerate(probabilities))
        loaded = {name: study.packet.load(wire) for name, wire in messages.items()}
        for message in loaded.values():
            self.assertNotIn("note", message)
        np.testing.assert_allclose(loaded["expected"]["vectors"][0], expected, atol=1e-6)
        np.testing.assert_allclose(loaded["residual"]["vectors"][0], output.states[1, 2])
        self.assertAlmostEqual(np.linalg.norm(loaded["random"]["vectors"]),
                               np.linalg.norm(loaded["residual"]["vectors"]), places=5)

    def test_kl_direction_and_rank_ties(self):
        received = np.log([0.4, 0.4, 0.2])
        written = np.log([0.1, 0.7, 0.2])
        result = study.score((received, {}), 1, written)
        self.assertEqual(result["rank"], 2)
        self.assertAlmostEqual(result["target_p"], 0.4)
        self.assertAlmostEqual(result["kl_bits"], 0.4 * math.log2(4) + 0.4 * math.log2(4 / 7))

    def test_separation_and_listener_selection(self):
        protocol = json.loads((HERE / "protocol.json").read_bytes())
        archive = json.loads((HERE.parent / "EXP-008-listener-calibration" / "order.json").read_bytes())
        self.assertIn("blue", study.check_inputs(protocol, archive))
        for word in ("blue", "apple", "clock", "book", "ocean", "x"):
            with self.subTest(word=word), self.assertRaises(ValueError):
                study.check_inputs({**protocol, "targets": [word]}, archive)

        def scores(hits):
            return [{"rank": 1 if index < hits else 2} for index in range(6)]

        calibration = {slug: {name: scores(0) for name in protocol["examples"]} for slug in ("first", "second")}
        calibration["first"].update(plain=scores(6), instruction=scores(5), red_blue=scores(5))
        calibration["second"].update(plain=scores(3), instruction=scores(4), red_blue=scores(4))
        outcome = study.choose(protocol, calibration)
        self.assertEqual(outcome["selected"], "instruction")
        self.assertFalse(outcome["passed"])
        calibration["second"]["red_blue"] = scores(5)
        self.assertTrue(study.choose(protocol, calibration)["passed"])

    def test_packet_receiver_has_only_a_placeholder_and_no_answer_list(self):
        engine = word_engine()
        protocol = {"targets": ["sea", "fire"], "placeholder": "x", "max_new_tokens": 4,
                    "seed": 4, "layer": 1, "dtype": "float16", "senders": {"sample": "she said {}."},
                    "examples": {"plain": [], "pair": ["red", "blue"]}, "example": "the {word}. ",
                    "listener": "the {} is"}
        tokens = {word: study.behaviour.single_token(engine, word) for word in ["sea", "fire", "x"]}
        with patch.object(study, "receive", wraps=study.receive) as called:
            data = study.reconstruct(engine, protocol, tokens)
        self.assertEqual(len(data["trials"]), 4)
        packets = [call.args for call in called.call_args_list if len(call.args) == 5]
        self.assertEqual(len(packets), 12)
        for _, prompt, slot, _, wire in packets:
            self.assertEqual(slot, tokens["x"])
            self.assertNotIn("sea", prompt)
            self.assertNotIn("fire", prompt)
            self.assertNotIn("note", study.packet.load(wire))
        self.assertEqual(len({args[-1] for args in packets}), 6)
        for trial in data["trials"]:
            self.assertEqual(set(trial["channels"]), set(study.CHANNELS))
            self.assertEqual(trial["channels"]["text"]["kl_bits"], 0)

    def test_both_swaps_must_win_among_the_same_original_misses(self):
        tokens = {"red": 1, "blue": 2, "pen": 3, "sea": 4}
        protocol = {"examples": {"red_blue": ["red", "blue"], "blue_red": ["blue", "red"],
                                 "red_pen": ["red", "pen"]}}

        def row(original, reversed_word, replacement):
            return {"outputs": {name: {"top_id": tokens[word], "target_p": 0.1,
                                       "rank": 1 if word == "sea" else 2}
                                for name, word in zip(protocol["examples"], [original, reversed_word, replacement])}}

        rows = [row("blue", "red", "pen"), row("blue", "blue", "pen"), row("sea", "red", "pen")]
        result = study.summarize_bridge(rows, protocol, tokens)
        self.assertEqual(result["misses"], 2)
        self.assertEqual(result["variants"]["blue_red"]["misses_now_last"], 1)
        self.assertFalse(result["follows_last"])
        rows.append(row("blue", "red", "pen"))
        self.assertTrue(study.summarize_bridge(rows, protocol, tokens)["follows_last"])

    def test_refuses_to_replace_evidence_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "results.md"
            existing.write_text("previous run", encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(HERE / "run.py"), "--offline",
                                     "--output-dir", directory], capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 2)
            self.assertIn("preserve earlier runs", result.stderr)
            self.assertEqual(existing.read_text(encoding="utf-8"), "previous run")
