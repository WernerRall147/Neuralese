"""EXP-011 archive, receiver and use-question checks without model downloads."""

import hashlib
import importlib.util
import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "experiments" / "EXP-011-packet-reuse"
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
spec = importlib.util.spec_from_file_location("packet_reuse", HERE / "run.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np

    try:
        from tests.test_dictionary import word_engine
    except ImportError:
        from test_dictionary import word_engine


class ArchiveTests(unittest.TestCase):
    def test_exact_original_packets_and_literal_key_split(self):
        archive = study.load_archive(PROTOCOL["source"])
        for slug, model in archive["models"].items():
            rows = study.source_rows(archive, PROTOCOL, slug)
            self.assertEqual([row["source_row"] for row in rows], list(range(24, 40)))
            self.assertEqual([row["source_row"] for row in rows if row["literal"]], [26, 27, 31, 33])
            self.assertEqual(rows[8]["clue"], "an instrument with a magnetic needle that points north")
            self.assertIn("navigation", rows[9]["clue"])
            for row in rows:
                prior = model["trials"][row["source_row"]]
                self.assertEqual(row["packets"], prior["packets"]["primary"])
                self.assertEqual(row["prior_word"], prior["responses"]["primary"]["real"]["first"])
                self.assertEqual(rows[row["swapped_from"]]["source_row"], prior["swapped_from"])

    def test_tampering_and_prompt_leaks_fail(self):
        with self.assertRaisesRegex(ValueError, "pinned run"):
            study.load_archive(dict(PROTOCOL["source"], results_lf_sha256="0" * 64))
        self.assertIn("What is this object used for?", study.fixed_prompt(PROTOCOL))
        for hint in ("COMPASS", "navigation", "finding north"):
            with self.assertRaises(ValueError):
                study.fixed_prompt(dict(PROTOCOL, receiver=hint + PROTOCOL["receiver"]))

    def test_complete_words_only(self):
        self.assertEqual(study.words(" Navigation", False), [])
        self.assertEqual(study.words(" Navigation", True), ["navigation"])
        self.assertEqual(study.words(" The compass\nnavigation.", False), ["the", "compass"])
        self.assertEqual(study.words("\nnavigation", True), [])

    def test_related_word_and_restricted_rank_cannot_rescue_a_miss(self):
        compass = PROTOCOL["items"][4]
        reply = {"text": " Compass: finding north.\nnavigation", "ended": True,
                 "uses": {"navigation": {"logp": -5}, "protection": {"logp": -6}}}
        self.assertEqual(study.score(reply, compass),
                         {"strict": False, "mention": True, "named": True, "restricted": True})
        reply["text"] = " Navigational.\nnavigation"
        reply["uses"]["protection"]["logp"] = -5
        self.assertFalse(any(study.score(reply, compass).values()))

    def test_compass_a_required_and_ties_fail(self):
        archive = study.load_archive(PROTOCOL["source"])
        rows = study.source_rows(archive, PROTOCOL, "qwen2.5-0.5b")
        miss = {"text": "", "ended": True, "uses": {item["use"]: {"logp": -10} for item in PROTOCOL["items"]}}
        hit = dict(miss, text=" Navigation.")
        for row in rows:
            row["responses"] = {site: {"real": miss, "random": miss} for site in study.POSITIONS}
            row["text"] = dict.fromkeys(("word", "label", "clue"), miss)
        model = {"trials": rows, "blank": miss}
        rows[9]["responses"]["answer"]["real"] = hit
        rows[8]["responses"]["description"]["real"] = hit
        self.assertFalse(study.summarize(model, PROTOCOL["items"])["passed"])
        rows[8]["responses"]["answer"]["real"] = hit
        summary = study.summarize(model, PROTOCOL["items"])
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["answer"]["absent"]["switches"], 1)
        self.assertEqual(summary["answer"]["all"]["channels"]["real"]["strict"], 2)
        rows[0]["responses"]["answer"]["random"] = dict(miss, text="protection")
        self.assertFalse(study.summarize(model, PROTOCOL["items"])["passed"])
        rows[10]["responses"]["answer"]["real"] = hit
        self.assertFalse(study.summarize(model, PROTOCOL["items"])["compass_a"])


class RecordedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = study.load_archive(PROTOCOL["source"])
        cls.data = json.loads((HERE / "results.json").read_bytes())

    def test_pinned_evidence_and_report(self):
        meta = self.data["provenance"]
        self.assertEqual(meta["protocol"], PROTOCOL)
        self.assertEqual(meta["protocol_lf_sha256"], study.digest((HERE / "protocol.json").read_text(encoding="utf-8")))
        self.assertEqual(meta["toolkit_commit"], "6b6c8d62719057f5b2510b9e11397fdce93211ef")
        self.assertEqual(meta["receiver"], study.fixed_prompt(PROTOCOL))
        self.assertEqual(meta["checkpoints"], self.archive["provenance"]["checkpoints"])
        self.assertEqual(set(self.data["models"]), set(meta["checkpoints"]))
        self.assertEqual(study.report(self.data), (HERE / "results.md").read_text(encoding="utf-8"))

    def test_wire_bytes_old_words_and_swapped_sources(self):
        for slug, model in self.data["models"].items():
            prior = self.archive["models"][slug]
            self.assertEqual(model["engine"], prior["engine"])
            self.assertEqual(model["layer"], self.archive["provenance"]["checkpoints"][slug]["layers"]["primary"])
            self.assertEqual(model["positions"], {"description": 2, "answer": len(model["receiver_ids"]) - 1})
            self.assertEqual(model["receiver_ids"][-1], prior["receiver_ids"][-1])
            expected = study.source_rows(self.archive, PROTOCOL, slug)
            for row, original in zip(model["trials"], expected, strict=True):
                self.assertEqual({name: row[name] for name in original}, original)
                for channel, wire in row["packets"].items():
                    self.assertEqual(hashlib.sha256(wire.encode("ascii")).hexdigest(), row["sha256"][channel])
                    header = study.packet.load(wire)
                    self.assertEqual(header["fingerprint"], model["engine"]["fingerprint"])
                    self.assertEqual(header["layer"], model["layer"])
                    self.assertNotIn("note", header)
                if row["word_fallback"]:
                    self.assertEqual(row["text"]["word"], model["blank"])

    def test_generations_and_ranks_reproduce_distinct_scores(self):
        for slug, model in self.data["models"].items():
            keys = {item["use"] for item in PROTOCOL["items"]}
            self.assertEqual(set(model["use_tokens"]), keys)
            self.assertEqual(len(set(model["use_tokens"].values())), len(keys))
            for index, row in enumerate(model["trials"]):
                for site in study.POSITIONS:
                    recorded = study.responses(model, index, site)
                    self.assertEqual(set(recorded), set(study.CHANNELS))
                    self.assertEqual(recorded["swapped"], model["trials"][row["swapped_from"]]["responses"][site]["real"])
                    for reply in recorded.values():
                        self.assertTrue(1 <= len(reply["ids"]) <= PROTOCOL["max_new_tokens"])
                        self.assertTrue(reply["ended"] or len(reply["ids"]) == PROTOCOL["max_new_tokens"])
                        words = study.words(reply["text"], reply["ended"])
                        self.assertEqual(reply["first"], words[0] if words else None)
                        self.assertEqual(set(reply["uses"]), keys)
                        for use, entry in reply["uses"].items():
                            self.assertTrue(math.isfinite(entry["logp"]) and entry["logp"] <= 0)
                            self.assertTrue(1 <= entry["rank"] <= model["engine"]["vocab_size"])
                            if entry["rank"] == 1:
                                self.assertEqual(reply["ids"][0], model["use_tokens"][use])
            summary = study.summarize(model, PROTOCOL["items"])
            self.assertEqual(summary, model["summary"])
            self.assertFalse(summary["passed"])
            for site in study.POSITIONS:
                self.assertEqual(summary[site]["all"]["channels"]["real"]["strict"], 0)
                self.assertEqual(summary[site]["all"]["channels"]["real"]["mention"], 0)
            absent = summary["answer"]["absent"]
            compass = model["trials"][8]["responses"]["answer"]["real"]
            outcome = (compass["first"], compass["uses"]["navigation"]["rank"], absent["prior_named"],
                       absent["switches"], absent["channels"]["real"]["restricted"], absent["channels"]["word"]["strict"])
            self.assertEqual(outcome, {"qwen2.5-0.5b": ("telescope", 320, 7, 0, 5, 2),
                                       "smollm2-135m": (None, 2626, 0, 0, 1, 0)}[slug])


@unittest.skipUnless(HAS_NUMPY, "numpy is not installed")
class ReceiverTests(unittest.TestCase):
    def test_packet_calls_are_isolated_from_text_comparisons(self):
        engine = word_engine()
        protocol = dict(PROTOCOL, receiver="the word: {input} is:", placeholder="x", max_new_tokens=2)
        archive = study.load_archive(PROTOCOL["source"])
        slug = "smollm2-135m"
        archive["provenance"]["protocol"]["models"][slug] = dict(engine.info(), layers={"primary": 1})
        saved = archive["models"][slug]
        saved["engine"] = engine.info()
        saved["receiver_ids"] = engine.encode(":")
        for row in saved["trials"][24:40]:
            row["packets"]["primary"] = {
                channel: study.packet.to_compact(study.packet.pack([engine.embed[token]], model=engine.name,
                                      fingerprint=engine.fingerprint, layer=1, dtype="float16"))
                for channel, token in (("real", 1), ("random", 2))}
        keys = {item["use"]: index for index, item in enumerate(protocol["items"])}
        with patch.object(study, "use_tokens", return_value=keys), \
                patch.object(engine, "generate", wraps=engine.generate) as calls:
            model = study.run_model(engine, slug, archive, protocol)
        blank, *rest = calls.call_args_list
        self.assertEqual(blank.args[0], engine.encode("the word: x is:"))
        self.assertIsNone(blank.kwargs["patches"])
        for call in rest[:64]:
            self.assertEqual(call.args, blank.args)
            self.assertIsNotNone(call.kwargs["patches"])
        self.assertTrue(rest[64:])
        self.assertTrue(all(call.kwargs["patches"] is None for call in rest[64:]))
        self.assertTrue(all(row["text"]["word"] == model["blank"] for row in model["trials"]))
        model["summary"] = study.summarize(model, protocol["items"])
        recorded = json.loads(json.dumps({"models": {slug: model}, "provenance": {"protocol": protocol}},
                                         allow_nan=False))
        self.assertIn("| 32 | compass | navigation | no |", study.report(recorded))

    def test_key_readout_does_not_limit_generation(self):
        engine = word_engine()
        ids = engine.encode("the word:")
        reply, logits = study.generate(engine, ids, 1)
        keys = study.use_tokens(engine, [{"use": word} for word in ("sea", "blue", "fire")])
        result = study.readout((reply, logits), keys)
        self.assertEqual(result["ids"], [int(logits.argmax())])
        for key, token in keys.items():
            self.assertEqual(result["uses"][key]["rank"], 1 + sum(logits > logits[token]))
        with self.assertRaises(ValueError):
            study.use_tokens(engine, [{"use": "sea fire"}])

    def test_identical_bytes_at_one_site_per_call(self):
        engine = word_engine()
        protocol = dict(PROTOCOL, receiver="the word: {input} is:", placeholder="x")
        ids, sites = study.receiver(engine, protocol)
        self.assertEqual(sites, {"answer": len(ids) - 1, "description": len(ids) - 3})
        wire = study.packet.to_compact(study.packet.pack([engine.embed[1]], model=engine.name,
                           fingerprint=engine.fingerprint, layer=1, dtype="float16"))
        for position in sites.values():
            patches = study.intervention(engine, wire, 1, position)
            self.assertEqual(list(patches[1]), [position])
            vector, mode = patches[1][position]
            self.assertEqual(mode, "replace")
            np.testing.assert_array_equal(vector, study.packet.load(wire)["vectors"][0])
            with patch.object(engine, "generate", wraps=engine.generate) as generate:
                reply, logits = study.generate(engine, ids, 4, patches)
            generate.assert_called_once_with(ids, max_new_tokens=4, temperature=0.0, top_k=1, patches=patches)
            self.assertEqual(reply["ids"][0], int(logits.argmax()))
        with self.assertRaises(ValueError):
            study.intervention(word_engine("a" * 64), wire, 1, 0)
        with self.assertRaises(ValueError):
            study.intervention(engine, wire, 0, 0)
