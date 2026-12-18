"""EXP-012 written gate, immutable receiver and recorded replay checks."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-012-use-calibration"
spec = importlib.util.spec_from_file_location("use_calibration", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
BASELINE = study.checked_json(study.BASELINE / "protocol.json", PROTOCOL["baseline_protocol_lf_sha256"])


class CalibrationTests(unittest.TestCase):
    def test_split_and_answer_leaks(self):
        forms = study.templates(PROTOCOL, BASELINE)
        self.assertEqual(forms["original"], BASELINE["receiver"])
        overlap = dict(PROTOCOL, selection=PROTOCOL["validation"])
        leaked = dict(PROTOCOL, candidates=[*PROTOCOL["candidates"][:-1],
                                            dict(PROTOCOL["candidates"][-1], prefix="Start with writing.\n")])
        for invalid in (overlap, leaked):
            with self.assertRaises(ValueError):
                study.templates(invalid, BASELINE)

    def test_only_complete_leading_uses(self):
        item = PROTOCOL["selection"][0]
        for text, ended, accepted, strict in ((" Photography.", False, True, True),
                                             ("Taking photos", True, True, False),
                                             ("taking photos", False, False, False),
                                             ("taking photographs.", True, False, False),
                                             ("a camera for photography", True, False, False),
                                             ("\nphotography.", True, False, False)):
            with self.subTest(text=text, ended=ended):
                self.assertEqual(study.leading_use({"text": text, "ended": ended}, item),
                                 {"accepted": accepted, "strict": strict})

    def test_selection_only_tie_break_and_both_gates(self):
        selection = {item["id"]: {"score": {"accepted": 8, "strict": 7}}
                     for item in reversed(PROTOCOL["candidates"])}
        self.assertEqual(study.choose(PROTOCOL, selection), "original")
        selection["pairs"]["score"]["strict"] = 8
        self.assertEqual(study.choose(PROTOCOL, selection), "pairs")
        selection["plain"]["score"]["accepted"] = 9
        self.assertEqual(study.choose(PROTOCOL, selection), "plain")
        for selected, held_out, passed in ((8, 8, True), (10, 7, False), (7, 10, False)):
            self.assertEqual(study.qualified(PROTOCOL, {"accepted": selected}, {"accepted": held_out}), passed)

    def test_winner_alone_sees_validation_without_packets(self):
        engine = Mock()
        engine.encode.side_effect = lambda prompt: [prompt]
        forms = study.templates(PROTOCOL, BASELINE)
        replies = [({"text": item["use"], "ended": True}, None) for item in PROTOCOL["selection"]] * len(forms)
        replies.extend([({"text": "", "ended": True}, None)] * len(PROTOCOL["validation"]))
        with patch.object(study.reuse, "generate", side_effect=replies) as generate, \
                patch.object(study.reuse, "receiver", return_value=([1], {})), \
                patch.object(study.reuse, "load_archive", side_effect=AssertionError("read packet data")):
            result = study.calibrate(engine, PROTOCOL, BASELINE, forms)
        self.assertFalse(result["qualified"])
        self.assertEqual(result["winner"], "original")
        expected = [form.format(input=item["object"]) for form in forms.values() for item in PROTOCOL["selection"]]
        expected.extend(forms["original"].format(input=item["object"]) for item in PROTOCOL["validation"])
        self.assertEqual([call.args[1][0] for call in generate.call_args_list], expected)
        self.assertTrue(all(len(call.args) == 3 and not call.kwargs for call in generate.call_args_list))

    def test_replay_rejects_disqualified_or_changed_receivers_before_inference(self):
        engine = Mock()
        engine.info.return_value = {"model": "tiny"}
        frozen = {"qualified": False, "engine": engine.info(), "template": "Item: {input}\nUse:",
                  "receiver_ids": [1, 2], "positions": {"answer": 1, "description": 0}}
        with patch.object(study.reuse, "run_model") as run, \
                patch.object(study.reuse, "receiver", return_value=([3, 2], frozen["positions"])):
            with self.assertRaisesRegex(ValueError, "gate failed"):
                study.replay(engine, "tiny", frozen, BASELINE, {}, {})
            with self.assertRaisesRegex(ValueError, "Frozen checkpoint"):
                study.replay(engine, "tiny", dict(frozen, qualified=True), BASELINE, {}, {})
            run.assert_not_called()

    def test_name_qualification_counts_distinct_objects_and_absent_trials(self):
        compass = BASELINE["items"][4]
        thermometer = BASELINE["items"][5]

        def trial(label, real, literal=False):
            return {"literal": literal, "text": {"label": {"text": label, "ended": True}},
                    "responses": {"answer": {"real": {"text": real, "ended": True}}}}

        rows = [trial("finding north", "navigation"), trial("finding north", "navigation", True),
                trial("thermometer", "measurement"), trial("thermometer", "measurement")]
        summary = study.compare_names({"trials": rows}, [compass, thermometer])
        self.assertEqual(summary["distinct_names"], {"strict": 0, "accepted": 1, "trials": 2})
        self.assertEqual(summary["conditional"]["accepted"], {"hits": 1, "trials": 1})
        self.assertEqual(summary["conditional"]["strict"], {"hits": 0, "trials": 0})

    def test_changed_wire_is_rejected(self):
        archive = study.reuse.load_archive(BASELINE["source"])
        old = study.checked_json(study.BASELINE / "results.json", PROTOCOL["baseline_results_lf_sha256"])
        slug = "qwen2.5-0.5b"
        model = old["models"][slug]
        study.verify_wires(archive, BASELINE, slug, model)
        model["trials"][8]["packets"]["real"] = model["trials"][9]["packets"]["real"]
        with self.assertRaisesRegex(ValueError, "wire"):
            study.verify_wires(archive, BASELINE, slug, model)

    def test_frozen_winner_recomputed_and_failed_checkpoint_skipped(self):
        forms = study.templates(PROTOCOL, BASELINE)
        pins = json.loads((study.HERE.parent / BASELINE["source"]["experiment"] / "protocol.json").read_bytes())["models"]
        frozen = {"provenance": {"protocol": PROTOCOL, "checkpoints": pins, "temperature": 0,
                                 "max_new_tokens": 12}, "models": {}}

        def written(items, correct):
            replies = [{"first": item["use"] if correct else None, "text": item["use"] if correct else "",
                        "ended": True, "ids": [2]} for item in items]
            return {"score": study.score_set(items, replies), "replies": replies}

        for index, (slug, pin) in enumerate(pins.items()):
            frozen["models"][slug] = {
                "engine": pin, "winner": "pairs", "template": forms["pairs"], "qualified": index == 0,
                "selection": {name: written(PROTOCOL["selection"], name == "pairs") for name in forms},
                "validation": written(PROTOCOL["validation"], index == 0),
            }
        first, second = pins
        engine = Mock()
        engine.info.return_value = pins[first]
        old = study.checked_json(study.BASELINE / "results.json", PROTOCOL["baseline_results_lf_sha256"])
        with patch("builtins.print"), patch.object(study, "load_engine", return_value=engine) as load, \
                patch.object(study, "replay", return_value={**old["models"][first], "written": {}}) as replay:
            models = study.execute(PROTOCOL, BASELINE, pins, True, frozen)
        self.assertEqual(list(models), [first])
        load.assert_called_once_with(pins[first]["model"], pins[first]["revision"], offline=True)
        self.assertEqual(replay.call_args.args[2], frozen["models"][first])
        for field, change in (("winner", "original"), ("template", forms["activity"]), ("qualified", True)):
            with patch.dict(frozen["models"][second], {field: change}), self.assertRaises(ValueError):
                study.check_freeze(frozen, PROTOCOL, BASELINE, forms, pins)
        frozen["models"][second]["validation"]["score"]["accepted"] = 10
        with self.assertRaisesRegex(ValueError, "score"):
            study.check_freeze(frozen, PROTOCOL, BASELINE, forms, pins)


class RecordedCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE / "results.json").read_bytes())
        cls.meta = cls.data["provenance"]
        cls.freeze = study.checked_json(HERE / "calibration.json", cls.meta["calibration_lf_sha256"])
        cls.old = study.checked_json(study.BASELINE / "results.json", PROTOCOL["baseline_results_lf_sha256"])
        cls.archive = study.reuse.load_archive(BASELINE["source"])

    def test_written_gates_precede_replay(self):
        pins = self.archive["provenance"]["checkpoints"]
        study.check_freeze(self.freeze, PROTOCOL, BASELINE, study.templates(PROTOCOL, BASELINE), pins)
        self.assertEqual(self.meta["calibration_lf_sha256"], "602f2085449687352d1f173be3ac1a3ff028dcd7fbfb2714d1b770c42c845cfc")
        self.assertEqual(self.meta["calibration_commit"], self.freeze["provenance"]["toolkit_commit"])
        self.assertEqual(self.meta["toolkit_commit"], "507ca2cf2d713ca64348d16cc1a1648f15d95efe")
        self.assertEqual(self.meta["items"], BASELINE["items"])
        for meta in (self.meta, self.freeze["provenance"]):
            self.assertEqual(study.checked_json(HERE / "protocol.json", meta["protocol_lf_sha256"]), meta["protocol"])
            self.assertEqual(meta["checkpoints"], pins)
        expected = {slug: study.gate_summary(model, BASELINE) for slug, model in self.freeze["models"].items()}
        self.assertEqual(self.data["gates"], expected)
        self.assertEqual(set(self.data["models"]), {slug for slug, gate in expected.items() if gate["qualified"]})
        self.assertEqual(set(self.data["models"]), {"qwen2.5-0.5b"})
        self.assertFalse(self.data["passed"])
        self.assertEqual(study.report(self.data), (HERE / "results.md").read_text(encoding="utf-8"))

    def test_replay_uses_exact_archived_bytes_and_scoring(self):
        slug = "qwen2.5-0.5b"
        model = self.data["models"][slug]
        frozen = self.freeze["models"][slug]
        before = self.old["models"][slug]
        for field in ("engine", "positions", "receiver_ids"):
            self.assertEqual(model[field], frozen[field])
        for field in ("layer", "use_tokens"):
            self.assertEqual(model[field], before[field])
        study.verify_wires(self.archive, BASELINE, slug, model)
        self.assertEqual(model["previous"], before["summary"]["answer"]["absent"]["channels"])
        for index, row in enumerate(model["trials"]):
            self.assertEqual(row["packets"], before["trials"][index]["packets"])
            for site in study.reuse.POSITIONS:
                for reply in study.reuse.responses(model, index, site).values():
                    words = study.reuse.words(reply["text"], reply["ended"])
                    self.assertEqual(reply["first"], words[0] if words else None)
                    self.assertTrue(1 <= len(reply["ids"]) <= BASELINE["max_new_tokens"])
                    self.assertTrue(reply["ended"] or len(reply["ids"]) == BASELINE["max_new_tokens"])
                    self.assertEqual(set(reply["uses"]), set(model["use_tokens"]))
        self.assertEqual(study.reuse.summarize(model, BASELINE["items"]), model["summary"])
        self.assertEqual(study.compare_names(model, BASELINE["items"]), model["written"])
        self.assertEqual(model["written"]["distinct_names"], {"trials": 8, "accepted": 6, "strict": 3})
        self.assertEqual(model["written"]["conditional"]["accepted"], {"hits": 0, "trials": 8})
        self.assertEqual(model["gain"], 0)
        self.assertFalse(model["passed"])
        compass = study.reuse.responses(model, 8, "answer")
        self.assertEqual(compass["real"]["first"], "radio")
        for channel in ("word", "clue", "label"):
            self.assertEqual(compass[channel]["first"], "navigation")
