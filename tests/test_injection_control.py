"""EXP-013 frozen receiver and written-state intervention checks. No downloads."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-013-injection-control"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
spec = importlib.util.spec_from_file_location("injection_control", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


class FrozenInputsTests(unittest.TestCase):
    def test_only_original_qualified_receiver_and_donors(self):
        receiver, prior = study.frozen_inputs(PROTOCOL)
        self.assertEqual(len(receiver["items"]), 8)
        self.assertEqual(receiver["items"][4]["object"], "compass")
        self.assertEqual(prior["positions"], {"answer": 75, "description": 71})
        self.assertNotIn("compass", study.reuse.fixed_prompt(receiver))
        for change in ({"calibration_lf_sha256": "0" * 64}, {"layer": 8}, {"donors": list(range(8))},
                       {"positions": {"answer": 71, "description": 75}}, {"dtype": "float32"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                study.frozen_inputs(dict(PROTOCOL, **change))

    def test_two_independent_decisions_and_control_tie(self):
        receiver, _ = study.frozen_inputs(PROTOCOL)
        items = receiver["items"]

        def reply(word):
            return {"first": word, "text": word or "", "ended": True}

        miss = reply(None)
        rows = [{"written": reply(item["use"]), "swapped_from": donor,
                 "responses": {source: {site: {"real": miss, "random": miss} for site in PROTOCOL["positions"]}
                               for source in PROTOCOL["sources"]}}
                for item, donor in zip(items, PROTOCOL["donors"], strict=True)]
        data = {"blank": miss, "self": {site: {"reply": miss} for site in PROTOCOL["positions"]}, "trials": rows}
        for row, item in zip(rows, items):
            row["responses"]["colon"]["answer"]["real"] = reply(item["use"])
            row["responses"]["word"]["description"]["real"] = reply(item["use"])
        rows[4]["responses"]["word"]["answer"]["real"] = reply("navigating")
        summary = study.summarize(data, PROTOCOL, items)
        self.assertFalse(summary["decisions"]["word"]["passed"])
        self.assertTrue(summary["decisions"]["colon"]["passed"])
        self.assertEqual(summary["cells"]["colon"]["answer"]["swapped"]["accepted"], 0)
        rows[4]["responses"]["word"]["answer"]["real"] = reply("navigation")
        self.assertTrue(study.summarize(data, PROTOCOL, items)["decisions"]["word"]["passed"])
        rows[0]["responses"]["word"]["answer"]["random"] = reply("protection")
        self.assertFalse(study.summarize(data, PROTOCOL, items)["decisions"]["word"]["passed"])
        data["self"]["answer"]["reply"] = reply("navigation")
        self.assertFalse(study.summarize(data, PROTOCOL, items)["decisions"]["colon"]["passed"])


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.engine = word_engine()
        self.template = "the word: {input}. the word:"
        self.ids = self.engine.encode(self.template.format(input="x"))
        self.sites = {"answer": len(self.ids) - 1, "description": 3}

    def test_last_name_token_is_causal_and_distinct_from_answer_cue(self):
        for name in ("sea", "red sea"):
            ids, positions = study.written_input(self.engine, self.template, name, self.ids, self.sites)
            end = positions["word"] + 1
            self.assertEqual(self.engine.token_text(ids[end - 1]), " sea")
            self.assertEqual(self.engine.token_text(ids[end]), ".")
            self.assertEqual(positions["colon"], len(ids) - 1)
            with patch.object(self.engine, "forward", wraps=self.engine.forward) as forward, \
                    patch.object(self.engine, "generate", side_effect=AssertionError("sender generated")):
                states = study.capture(self.engine, ids, 1, positions)
                forward.assert_called_once_with(ids, collect=True, logits=None)
            prefix = self.engine.forward(ids[:end], collect=True, logits=None).states[1, -1]
            np.testing.assert_allclose(states["word"], prefix, rtol=1e-5, atol=1e-5)
            changed = ids[:end] + [self.engine.encode(" x")[0]] * (len(ids) - end)
            altered = study.capture(self.engine, changed, 1, positions)
            np.testing.assert_array_equal(states["word"], altered["word"])
            self.assertFalse(np.allclose(states["colon"], altered["colon"]))
            self.assertFalse(np.allclose(states["word"], states["colon"]))

    def test_same_single_packet_at_one_site_per_call(self):
        vector = self.engine.embed[2]
        packets = study.make_packets(self.engine, 1, vector, 10013)
        self.assertEqual(packets, study.make_packets(self.engine, 1, vector, 10013))
        self.assertNotEqual(packets["real"], packets["random"])
        header = study.packet.load(packets["real"])
        self.assertNotIn("note", header)
        self.assertEqual((header["count"], header["layer"], header["dtype"]), (1, 1, "float16"))
        for position in self.sites.values():
            with patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                study.receive(self.engine, self.ids, 1, position, packets["real"], 2, {"sea": 14})
            self.assertEqual(generate.call_args.args, (self.ids,))
            patches = generate.call_args.kwargs["patches"]
            self.assertEqual(list(patches), [1])
            self.assertEqual(list(patches[1]), [position])
            values, mode = patches[1][position]
            self.assertEqual(mode, "replace")
            np.testing.assert_array_equal(values, vector.astype(np.float16))

    def test_all_patched_calls_share_the_blank_ids_and_check_reference(self):
        items = [{"object": "sea", "use": "wet", "related": []},
                 {"object": "fire", "use": "hot", "related": []}]
        receiver = {"receiver": self.template, "items": items, "placeholder": "x",
                    "positions": list(self.sites), "max_new_tokens": 2}
        protocol = dict(PROTOCOL, layer=1, positions=self.sites, donors=[1, 0],
                        primary=dict(PROTOCOL["primary"], object="sea", use="wet"))

        def direct(name):
            ids = self.engine.encode(self.template.format(input=name))
            return study.reuse.generate(self.engine, ids, 2)[0]

        prior = {"engine": self.engine.info(), "receiver_ids": self.ids, "layer": 1,
                 "use_tokens": study.reuse.use_tokens(self.engine, items), "blank": direct("x"),
                 "trials": [{"text": {"label": direct(name)}} for name in ("sea", "sea", "fire", "fire")]}
        with patch.object(self.engine, "generate", wraps=self.engine.generate) as calls:
            data = study.run_model(self.engine, protocol, receiver, prior)
        patched = [call for call in calls.call_args_list if call.kwargs["patches"]]
        self.assertEqual(len(patched), 2 + 2 * 2 * 2 * 2 + 4)
        self.assertTrue(all(call.args == (self.ids,) for call in patched))
        for index, row in enumerate(data["trials"]):
            for source in protocol["sources"]:
                for site in self.sites:
                    self.assertEqual("unrounded" in row["responses"][source][site], index == 0)
        data["provenance"] = {"protocol": protocol, "items": items}
        data["summary"] = study.summarize(data, protocol, items)
        report = study.report(json.loads(json.dumps(data, allow_nan=False)))
        self.assertIn("| sea | wet | 3 | 7 |", report)
        self.assertIn("| colon | answer | self |", report)
        prior["trials"][1]["text"]["label"]["ids"] = []
        with patch.object(study, "receive") as receive, self.assertRaisesRegex(ValueError, "Written control"):
            study.run_model(self.engine, protocol, receiver, prior)
        receive.assert_not_called()
