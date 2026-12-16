"""Tests for EXP-008 using local fixtures only."""

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-008-listener-calibration"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    spec = importlib.util.spec_from_file_location("calibration", HERE / "run.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class CalibrationTests(unittest.TestCase):
    def test_split_separation_and_balance(self):
        original = json.loads((study.BASE / "protocol.json").read_bytes())
        study.check_splits(PROTOCOL, original)
        with self.assertRaises(ValueError):
            study.check_splits({**PROTOCOL, "validation": original["labels"]}, original)
        for split in ("calibration", "validation"):
            schedule = list(study.rotations(PROTOCOL[split]))
            self.assertEqual(len(schedule), 60)
            for word in PROTOCOL[split]:
                self.assertEqual([sum(cards[slot] == word for cards, _ in schedule) for slot in range(3)],
                                 [10, 10, 10])

    def test_worst_model_then_total_then_fixed_order(self):
        def scores(*counts):
            return {key: {"correct": count, "trials": 100}
                    for key, count in zip(PROTOCOL["candidates"], counts)}

        first = scores(100, 83, 84)
        second = scores(75, 80, 80)
        models = {"first": first, "second": second}
        self.assertEqual(study.select_listener(PROTOCOL, models), "examples")
        first["instruction"]["correct"] = 84
        self.assertEqual(study.select_listener(PROTOCOL, models), "instruction")
        score = {"correct": 144, "trials": 180, "position_trials": [60] * 3}
        self.assertTrue(study.passes_gate(PROTOCOL, {**score, "by_position": [40, 52, 52]}))
        self.assertFalse(study.passes_gate(PROTOCOL, {**score, "by_position": [39, 53, 52]}))

    def test_rotation_detects_position_bias_not_word_preference(self):
        rows = []
        for cards, targets in study.rotations(["sea", "fire", "sun"]):
            pinned = [0.8 if word == "sea" else 0.1 for word in cards]
            for target in targets:
                rows.append({"cards": cards, "target": target, "channels": {
                    "blank": {"p": pinned, "mass": 0.1}, "text": {"p": [0.8, 0.1, 0.1], "mass": 0.5},
                }})
        self.assertEqual(study.diagnose(rows)["order_changes"], 3)
        self.assertEqual(study.diagnose(rows)["by_position"], [3, 0, 0])
        self.assertEqual(study.diagnose(rows, "blank")["order_changes"], 0)

    def test_real_tiny_listener_and_restricted_probabilities(self):
        engine = word_engine()
        labels = ["sea", "fire", "sun"]
        tokens = {word: study.behaviour.single_token(engine, word) for word in labels}
        rows = study.measure(engine, "the {{}} is", " x", tokens, study.rotations(labels))
        self.assertEqual(study.diagnose(rows, "blank")["correct"], 3)
        self.assertEqual(study.diagnose(rows)["order_changes"], 0)
        for row in rows:
            for result in row["channels"].values():
                self.assertAlmostEqual(sum(result["p"]), 1)
                self.assertTrue(0 < result["mass"] < 1)

    def test_replay_holds_messages_and_scene_order_fixed(self):
        engine = word_engine()
        labels = ["sea", "fire", "sun"]
        original = {"labels": labels, "speaker_prefix": "she said", "speaker_suffix": ". the word is",
                    "placeholder": " x", "layer": 1, "seed": 7, "dtype": "float16"}
        protocol = {"listeners": {"original": "the {{}} is", "same": "she said the {{}} was"},
                    "reference_contexts": ["the word", "she said the"]}
        schedule = [{"cards": labels, "target": index, "trace_id": str(index)} for index in (2, 0, 1)]
        data = study.replay(engine, protocol, original, schedule, "same")
        outcome = study.replay_summary(data, "same")
        old, new = data["listeners"].values()
        self.assertEqual([trial["trace_id"] for trial in new], ["2", "0", "1"])
        for earlier, later in zip(old, new):
            for channel in study.game.VECTORS:
                self.assertEqual(earlier["channels"][channel]["reads"], later["channels"][channel]["reads"])
        for name, delta in outcome["paired"].items():
            original_hits = outcome["listeners"]["original"]["channels"][name]["correct"]
            changed_hits = outcome["listeners"]["same"]["channels"][name]["correct"]
            self.assertEqual(delta["gained"] - delta["lost"], changed_hits - original_hits)
        with self.assertRaises(ValueError):
            study.paired_changes(old, list(reversed(new)), "residual")
