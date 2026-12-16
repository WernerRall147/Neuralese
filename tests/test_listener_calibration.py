"""Tests for EXP-008 using local fixtures only."""

import hashlib
import importlib.util
import itertools
import json
import math
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-008-listener-calibration"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    spec = importlib.util.spec_from_file_location("calibration", HERE / "run.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    probe_spec = importlib.util.spec_from_file_location("order_probe", HERE / "order_probe.py")
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)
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

    def test_swap_pairs_hold_target_and_position_fixed(self):
        def row(cards, slot, answer):
            return {"cards": list(cards), "target": slot, "channels": {
                "text": {"p": [int(index == answer) for index in range(3)]},
            }}

        before = [row("abc", 0, 1), row("abc", 1, 2), row("abc", 2, 2)]
        after = [row("bac", 2, 2), row("cba", 1, 0), row("acb", 0, 1)]
        counts = probe.swap_scores(before, after, "text")
        self.assertEqual([slot["both_next"] for slot in counts], [1, 0, None])
        self.assertEqual([slot["changed_word"] for slot in counts], [1, 0, 0])
        self.assertEqual([slot["both_target"] for slot in counts], [0, 0, 1])
        with self.assertRaises(ValueError):
            probe.swap_scores(before, before, "text")

    def test_original_swap_uses_original_word_and_trace(self):
        engine = word_engine()
        labels = ["sea", "fire", "sun"]
        source = {"labels": labels, "listener": "the {cards}. the {{}} is"}
        original = [{"trace_id": str(slot), "cards": labels, "target": slot,
                     "channels": {"text": {"p": [0.1, 0.2, 0.7]}}} for slot in range(3)]
        result = probe.original_swaps(engine, {"trials": original, "provenance": {"protocol": source}})
        for slot, row in enumerate(result["trials"]):
            self.assertEqual(row["trace_id"], str(slot))
            self.assertEqual(row["cards"][slot], labels[slot])
            self.assertNotEqual(row["cards"], labels)
            self.assertAlmostEqual(sum(row["channels"]["text"]["p"]), 1)

    def test_correct_forced_choice_is_not_a_free_token_hit(self):
        from unittest.mock import patch

        engine = word_engine()
        labels = ["sea", "fire", "sun"]
        ids = {word: study.behaviour.single_token(engine, word) for word in labels}
        row = {"cards": labels, "target": 1, "channels": {"text": {"p": [0.1, 0.7, 0.2]}}}
        logits = study.np.zeros(engine.output_size)
        logits[ids["fire"]] = 1
        logits[0] = 2
        with patch.object(engine, "forward") as forward:
            forward.return_value.logits = logits
            result = probe.full_vocabulary(engine, "the {{}} is", ids, [row])
        self.assertEqual(result["scores"], {"trials": 1, "correct": 0, "restricted_correct": 1,
                                            "different_from_cached": 0})

    def test_validation_can_fail_the_gate_but_cannot_choose_another_prompt(self):
        def trials(correct):
            rows = []
            for target in range(3):
                answer = target if correct else (target + 1) % 3
                probabilities = [0.8 if index == answer else 0.1 for index in range(3)]
                rows.append({"cards": ["sea", "fire", "sun"], "target": target, "channels": {
                    "text": {"p": probabilities, "mass": 0.1}, "blank": {"p": [1 / 3] * 3, "mass": 0.1},
                }})
            return rows

        calibration = {slug: {name: trials(name == "instruction") for name in PROTOCOL["listeners"]}
                       for slug in PROTOCOL["models"]}
        validation = {slug: {name: trials(name == "same") for name in PROTOCOL["listeners"]}
                      for slug in PROTOCOL["models"]}
        scores = study.summarize({"provenance": {"protocol": PROTOCOL}, "calibration": calibration,
                                  "validation": validation, "replay": {}})
        self.assertEqual(scores["selected"], "instruction")
        self.assertFalse(scores["passed"])
        for gate in scores["gates"].values():
            self.assertEqual(gate, {"calibration": True, "validation": False})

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


class EvidenceChecks:
    def check_english(self, data, split, protocol):
        expected = Counter()
        for triple in itertools.combinations(protocol[split], 3):
            for order in (triple, (*triple[1:], triple[0]), (triple[2], *triple[:2])):
                expected.update((order, position) for position in range(3))
        for slug in protocol["models"]:
            prompts = data[split][slug]
            self.assertEqual(set(prompts), set(protocol["listeners"]))
            for name, rows in prompts.items():
                self.assertEqual(Counter((tuple(row["cards"]), row["target"]) for row in rows), expected)
                correct = [0, 0, 0]
                for row in rows:
                    for values in row["channels"].values():
                        self.assertTrue(0 < values["mass"] <= 1)
                        self.assertAlmostEqual(sum(values["p"]), 1)
                    scores = row["channels"]["text"]["p"]
                    correct[row["target"]] += scores.index(max(scores)) == row["target"]
                aggregate = data["summary"][split][slug][name]
                self.assertEqual(aggregate["correct"], sum(correct))
                self.assertEqual(aggregate["by_position"], correct)

    def check_pairs(self, data, schedule):
        from neuralese.lab import packet

        selected = data["summary"]["selected"]
        for slug, model in data["replay"].items():
            listeners = model["listeners"]
            for messages in model["messages"].values():
                for channel in ("residual", "expected", "random"):
                    parsed = packet.load(messages[channel])
                    self.assertEqual(parsed["fingerprint"], data["provenance"]["engines"][slug]["fingerprint"])
                    self.assertNotIn("note", parsed)
            for name in ("original", selected):
                rows = listeners[name]
                self.assertEqual([{key: row[key] for key in ("trace_id", "cards", "target")} for row in rows], schedule)
                for offset in range(0, len(rows), 3):
                    group = rows[offset:offset + 3]
                    written = {row["target"]: row["channels"]["text"]["p"] for row in group}
                    for row in group:
                        for key in ("residual", "expected", "random"):
                            channel = row["channels"][key]
                            for position, english in written.items():
                                expected = sum(left * math.log2(left / right) for left, right in zip(channel["p"], english))
                                self.assertAlmostEqual(expected, channel["kl_bits"][position], places=9)
            for key in ("text", "blank", "residual", "expected", "random"):
                outcomes = []
                for before, after in zip(listeners["original"], listeners[selected], strict=True):
                    old, new = before["channels"][key], after["channels"][key]
                    self.assertEqual(old.get("reads"), new.get("reads"))
                    outcomes.append(tuple(row["p"].index(max(row["p"])) == before["target"] for row in (old, new)))
                counts = Counter(outcomes)
                self.assertEqual(data["summary"]["replay"][slug]["paired"][key], {
                    "gained": counts[False, True], "lost": counts[True, False],
                })


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class EndToEndTests(EvidenceChecks, unittest.TestCase):
    def test_runner_and_report_on_tiny_models(self):
        from unittest.mock import patch

        pin = {"model": "tiny", "revision": None, "fingerprint": "0" * 64}
        protocol = {**PROTOCOL, "models": {"first": pin, "second": pin},
                    "reference_contexts": ["the word", "she said the"],
                    "calibration": ["sun", "sea", "fire"], "validation": ["wet", "hot", "water"],
                    "listeners": {"original": "the {{}} is", "same": "she said the {{}} was",
                                  "instruction": "the word {{}} and the", "examples": "she said {{}} is",
                                  "no_list": "the {{}} and"}}
        original = {"labels": ["blue", "cold", "big"], "speaker_prefix": "she said",
                    "speaker_suffix": ". the word is", "placeholder": " x", "layer": 1, "seed": 7,
                    "dtype": "float16", "listener": protocol["listeners"]["original"]}
        schedule = [{"cards": original["labels"], "target": target, "trace_id": str(target)} for target in (2, 1, 0)]
        with patch.object(study, "load_engine", side_effect=lambda *args, **kwargs: word_engine()), \
                patch.object(study, "version", return_value="fixture"):
            data = study.run(protocol, original, schedule, True)
        self.check_english(data, "calibration", protocol)
        self.check_english(data, "validation", protocol)
        self.check_pairs(data, schedule)
        self.assertEqual(study.summarize(json.loads(json.dumps(data, allow_nan=False))), data["summary"])
        self.assertIn("Joint calibration and validation gates", study.report(data))


class RecordedCalibrationTests(EvidenceChecks, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE / "results.json").read_bytes())
        cls.original = json.loads((HERE.parent / "EXP-007-hidden-card" / "results.json").read_bytes())

    def test_recorded_english_and_pins(self):
        provenance = self.data["provenance"]
        self.assertEqual(provenance["protocol"], PROTOCOL)
        self.assertEqual(provenance["sender_protocol"], self.original["provenance"]["protocol"])
        self.assertEqual(set(self.data["replay"]), set(PROTOCOL["models"]))
        for slug, pin in PROTOCOL["models"].items():
            self.assertEqual({key: provenance["engines"][slug][key] for key in pin}, pin)
        for split in ("calibration", "validation"):
            self.check_english(self.data, split, PROTOCOL)

    def test_recorded_replay_and_reference_schedule(self):
        schedule = [{key: row[key] for key in ("trace_id", "cards", "target")} for row in self.original["trials"]]
        digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
        self.assertEqual(self.data["provenance"]["schedule_sha256"], digest)
        self.check_pairs(self.data, schedule)
        baseline = self.data["replay"]["smollm2-135m"]
        self.assertEqual(baseline["messages"], self.original["messages"])
        for trial, archived in zip(baseline["listeners"]["original"], self.original["trials"], strict=True):
            for name, channel in archived["channels"].items():
                self.assertEqual(trial["channels"][name]["p"], channel["p"])
        for slug in PROTOCOL["models"]:
            scores = self.data["summary"]["replay"][slug]["listeners"]
            for result in scores.values():
                self.assertEqual(result["channels"]["blank"]["correct"], result["scenes"])

    def test_recorded_probe_has_the_same_words_and_swapped_distractors(self):
        evidence = json.loads((HERE / "order.json").read_bytes())
        original_bytes = (HERE / "results.json").read_text(encoding="utf-8").encode()
        self.assertEqual(hashlib.sha256(original_bytes).hexdigest(), evidence["provenance"]["study_sha256"])
        self.assertEqual(evidence["provenance"]["protocol"], PROTOCOL)
        self.assertEqual(set(evidence["models"]), set(PROTOCOL["models"]))
        for slug, prompts in evidence["models"].items():
            self.assertEqual(set(prompts), {"original", self.data["summary"]["selected"]})
            for name, result in prompts.items():
                source = self.data["validation"][slug][name]
                free = result["full_vocabulary"]
                self.assertEqual(free["scores"]["trials"], len(source))
                self.assertEqual(free["scores"]["correct"], sum(row["top_id"] == row["target_id"] for row in free["trials"]))
                for cached, direct in zip(source, free["trials"], strict=True):
                    self.assertEqual((cached["cards"], cached["target"]), (direct["cards"], direct["target"]))
                    probs = cached["channels"]["text"]["p"]
                    self.assertEqual(direct["restricted"], probs.index(max(probs)))
                    if direct["top_id"] == direct["target_id"]:
                        self.assertEqual(direct["top_token"], " " + direct["cards"][direct["target"]])
                for channel in ("text", "blank"):
                    self.check_swaps(source, result["reversed"], result["scores"][channel], channel)
        historical = evidence["exp007_swaps"]
        self.check_swaps(self.original["trials"], historical["trials"], historical["scores"], "text")

    def check_swaps(self, source, reversed_rows, scores, channel):
        def key(row):
            slot = row["target"]
            return frozenset(row["cards"]), row["cards"][slot], slot

        partners = {key(row): row for row in reversed_rows}
        self.assertEqual(len(partners), len(source))
        following = [0, 0, None]
        for row in source:
            partner = partners.pop(key(row))
            self.assertNotEqual(row["cards"], partner["cards"])
            slot = row["target"]
            if slot < 2:
                probabilities = [trial["channels"][channel]["p"] for trial in (row, partner)]
                following[slot] += all(values.index(max(values)) == slot + 1 for values in probabilities)
        self.assertEqual(following, [counts["both_next"] for counts in scores])
        self.assertEqual(sum(counts["pairs"] for counts in scores), len(source))

    @unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
    def test_report_and_prompt_selection_are_reproducible(self):
        self.assertEqual(study.summarize(self.data), self.data["summary"])
        self.assertEqual(study.report(self.data), (HERE / "results.md").read_text(encoding="utf-8"))
