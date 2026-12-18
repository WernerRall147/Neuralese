"""EXP-010 evidence and isolated sender/receiver tests, without model downloads."""

import hashlib
import importlib.util
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-010-derived-concepts"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
spec = importlib.util.spec_from_file_location("derived_concepts", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


class ProtocolTests(unittest.TestCase):
    def test_clue_not_answer(self):
        prompts = study.sender_prompts(PROTOCOL)
        self.assertEqual(len(prompts), 48)
        self.assertIn("a yellow fruit that grows in bunches", prompts[0])
        self.assertNotIn("banana", prompts[0].lower())
        for change in ({"sender": "BANANAS: {clue}"}, {"receiver": "answer: onion"},
                       {"receiver": PROTOCOL["items"][0]["clues"][0]}, {"sender": "no slot"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.sender_prompts({**PROTOCOL, **change})

    def test_swaps_keep_paraphrase_and_change_concept(self):
        donors = [study.donor_index(index) for index in range(48)]
        self.assertEqual(sorted(donors), list(range(48)))
        for index, other in enumerate(donors):
            self.assertEqual(index % 2, other % 2)
            self.assertEqual(index // 8, other // 8)
            self.assertNotEqual(index // 2, other // 2)

    def test_score_only_complete_first_line_words(self):
        for text, ended, expected in ((" Banana!", False, ("banana", "banana")),
                                      (" A banana\n", False, ("a", "banana")),
                                      (" the the banana.", False, ("the", "the")),
                                      (" banana", False, (None, None)),
                                      (" banana", True, ("banana", "banana")),
                                      (" bananas. banana", True, ("bananas", "bananas")),
                                      ("\nbanana.", True, (None, None))):
            self.assertEqual(study.words(text, ended), expected)

    def test_primary_needs_a_pair_and_strict_wins(self):
        items = PROTOCOL["items"][:4]
        miss = {"first": None, "after_article": None}
        hit = {"first": "banana", "after_article": "banana"}
        trials = [{"item": index // 2, "clue": index % 2, "swapped_from": study.donor_index(index),
                   "direct": miss, "responses": {depth: {"real": miss, "random": miss} for depth in study.DEPTHS}}
                  for index in range(8)]
        model = {"trials": trials, "blank": miss}
        for row in trials[:2]:
            row["responses"]["late"]["real"] = hit
        trials[0]["direct"] = hit
        trials[0]["responses"]["primary"]["real"] = hit
        self.assertFalse(study.summarize(model, items)["passed"])
        trials[1]["responses"]["primary"]["real"] = hit
        summary = study.summarize(model, items)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["depths"]["primary"]["real"],
                         {"hits": 2, "both": 1, "after_article": 2, "also_direct": 1})
        for row in trials[:2]:
            row["responses"]["primary"]["random"] = hit
        self.assertFalse(study.summarize(model, items)["passed"])


class RecordedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE / "results.json").read_bytes())

    def test_frozen_inputs_and_generated_report(self):
        metadata = self.data["provenance"]
        text = (HERE / "protocol.json").read_text(encoding="utf-8")
        self.assertEqual(metadata["protocol_lf_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(metadata["protocol"], PROTOCOL)
        self.assertEqual(metadata["toolkit_commit"], "e475e91b93cc1133d931d0b1abb4672e358fd715")
        self.assertEqual(metadata["checkpoints"], PROTOCOL["models"])
        self.assertEqual(metadata["temperature"], 0)
        self.assertEqual(set(self.data["models"]), set(PROTOCOL["models"]))
        self.assertEqual(study.report(self.data), (HERE / "results.md").read_text(encoding="utf-8"))

    def test_one_state_per_packet_and_norm_matched_controls(self):
        for slug, model in self.data["models"].items():
            pin = PROTOCOL["models"][slug]
            engine = model["engine"]
            for key in ("model", "revision", "fingerprint"):
                self.assertEqual(engine[key], pin[key])
            for row in model["trials"]:
                self.assertEqual(set(row["packets"]), set(study.DEPTHS))
                for depth, wires in row["packets"].items():
                    self.assertEqual(set(wires), {"real", "random"})
                    self.assertNotEqual(wires["real"], wires["random"])
                    norms = []
                    for wire in wires.values():
                        self.assertTrue(wire.startswith("NL1:"))
                        received = study.packet.load(wire)
                        self.assertNotIn("note", received)
                        self.assertEqual(received["model"], pin["model"])
                        self.assertEqual(received["fingerprint"], pin["fingerprint"])
                        self.assertEqual(received["dim"], engine["d_model"])
                        self.assertEqual(received["count"], 1)
                        self.assertEqual(received["dtype"], "float16")
                        self.assertEqual(received["layer"], pin["layers"][depth])
                        self.assertLess(received["layer"], engine["layers"])
                        norms.append(math.hypot(*received["vectors"][0]))
                    self.assertTrue(math.isclose(*norms, rel_tol=0.001))

    def test_recompute_words_and_primary_criterion(self):
        for slug, model in self.data["models"].items():
            replies = [model["blank"]]
            for row in model["trials"]:
                replies.append(row["direct"])
                self.assertEqual(set(row["responses"]), set(study.DEPTHS))
                for channels in row["responses"].values():
                    self.assertEqual(set(channels), {"real", "random"})
                    replies.extend(channels.values())
            for reply in replies:
                self.assertTrue(1 <= len(reply["ids"]) <= PROTOCOL["max_new_tokens"])
                if not reply["ended"]:
                    self.assertEqual(len(reply["ids"]), PROTOCOL["max_new_tokens"])
                self.assertEqual(study.words(reply["text"], reply["ended"]),
                                 (reply["first"], reply["after_article"]))
            summary = study.summarize(model, PROTOCOL["items"])
            self.assertEqual(summary, model["summary"])
            primary = summary["depths"]["primary"]
            self.assertEqual([primary[name]["hits"] for name in study.CONTROLS], [0, 0, 0])
            outcome = (primary["direct"]["hits"], primary["real"]["hits"], primary["real"]["both"],
                       primary["real"]["also_direct"], summary["passed"])
            self.assertEqual(outcome, {"smollm2-135m": (0, 0, 0, 0, False),
                                       "qwen2.5-0.5b": (31, 11, 4, 10, True)}[slug])


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class TransferTests(unittest.TestCase):
    def test_fixed_listener_and_separate_direct_runs(self):
        engine = word_engine()
        pin = dict(engine.info(), layers=dict.fromkeys(study.DEPTHS, 1))
        items = [{"answer": answer, "clues": [word, "the word " + word]}
                 for answer, word in zip(("one", "two", "three", "four"), ("hot", "red", "wet", "blue"))]
        protocol = dict(PROTOCOL, items=items, sender="the {clue}:", receiver="she said:", max_new_tokens=2)
        prompts = study.sender_prompts(protocol)
        with patch.object(engine, "generate", wraps=engine.generate) as generate:
            model = study.run_model(engine, pin, protocol, prompts)
        blank, *calls = generate.call_args_list
        self.assertEqual(blank.args[0], engine.encode(protocol["receiver"]))
        self.assertIsNone(blank.kwargs["patches"])
        packets, direct = calls[:-len(prompts)], calls[-len(prompts):]
        self.assertEqual(len(packets), 2 * len(prompts) * len(study.DEPTHS))
        for call in packets:
            self.assertEqual(call.args, blank.args)
            self.assertIsNotNone(call.kwargs["patches"])
        for call, prompt in zip(direct, prompts, strict=True):
            self.assertIsNone(call.kwargs["patches"])
            self.assertEqual(call.args[0], engine.encode(prompt))
        self.assertEqual(study.summarize(model, items)["trials"], len(prompts))

    def test_whole_continuation_decoded_without_stop_token(self):
        engine = word_engine()
        with patch.object(engine, "stop_ids", {0}), \
                patch.object(engine, "generate", return_value=[{"id": 3}, {"id": 4}, {"id": 0}]), \
                patch.object(engine.tokenizer, "decode", return_value=" toothbrush") as decode:
            result = study.generate(engine, [1], 8)
        decode.assert_called_once_with([3, 4])
        self.assertEqual(result["first"], "toothbrush")
        self.assertEqual(result["ids"], [3, 4, 0])

    def test_capture_only_final_cue_before_any_answer(self):
        engine = word_engine()
        prompt = "the word wet:"
        ids = engine.encode(prompt)
        layers = dict.fromkeys(study.DEPTHS, 1)
        with patch.object(engine, "forward", wraps=engine.forward) as forward, \
                patch.object(engine, "generate", side_effect=AssertionError("sender generated")):
            packets = study.capture(engine, prompt, layers, "float16", 10)
            forward.assert_called_once_with(ids, collect=True, logits=None)
        expected = engine.forward(ids, collect=True).states[1, -1].astype(np.float16)
        real = study.packet.load(packets["primary"]["real"])
        self.assertNotIn("note", real)
        self.assertEqual(real["count"], 1)
        np.testing.assert_array_equal(real["vectors"][0], expected)
        control = study.packet.load(packets["primary"]["random"])["vectors"][0]
        self.assertFalse(np.allclose(control, expected))
        self.assertAlmostEqual(np.linalg.norm(control) / np.linalg.norm(expected), 1.0, places=2)

    def test_patch_replaces_only_the_receivers_last_token(self):
        engine = word_engine()
        ids = engine.encode("she said:")
        wire = study.capture(engine, "the word hot:", dict.fromkeys(study.DEPTHS, 1), "float16", 10)["primary"]["real"]
        with patch.object(engine, "generate", wraps=engine.generate) as generate:
            result = study.generate(engine, ids, 4, wire)
        self.assertEqual(generate.call_args.args, (ids,))
        patches = generate.call_args.kwargs["patches"]
        self.assertEqual(list(patches), [1])
        self.assertEqual(list(patches[1]), [len(ids) - 1])
        self.assertEqual(patches[1][len(ids) - 1][1], "replace")
        self.assertEqual(result["ids"][0], int(engine.forward(ids, patches=patches).logits.argmax()))
        with self.assertRaises(ValueError):
            study.generate(word_engine("f" * 64), ids, 4, wire)
        received = study.packet.load(wire)
        for change in ({"note": "label"}, {"layer": 0}, {"layer": engine.n_layers}, {"dtype": "float32"}):
            metadata = dict(model=engine.name, fingerprint=engine.fingerprint, layer=1, dtype="float16")
            invalid = study.packet.pack(received["vectors"], **{**metadata, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.generate(engine, ids, 4, study.packet.to_compact(invalid))