"""Benchmark builder, command line and feasibility script on synthetic data only."""

import contextlib
import copy
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.benchmark import pandora
from src.benchmark.contract import ManifestError, load_manifest

try:
    import torch
    import peft  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "benchmark" / "configs" / "pandora_benchmark_proposed_v1.json"
TRAITS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
USERS = 40


def words(start, count):
    return " ".join(f"w{(start + i) % 800}" for i in range(count))


def write_raw(root, *, users=USERS):
    """``users`` good users plus one of each kind that must be excluded."""
    profiles, comments = root / "author_profiles.csv", root / "comments.csv"
    rows = []
    for index in range(users):
        scores = [(index * step) % 101 for step in (7, 11, 13, 17, 19)]
        rows.append({"author": f"Name{index:02d}", "type": ("scores", "percentiles", "")[index % 3],
                     "test_name": ("truity", "ipip120")[index % 2], **dict(zip(TRAITS, scores))})
    base = dict.fromkeys(TRAITS, 50)
    rows += [{"author": "Described", "type": "description", "test_name": "truity", **base},
             {"author": "Partial", "type": "scores", "test_name": "truity", **base, "openness": ""},
             {"author": "Outside", "type": "scores", "test_name": "truity", **base, "openness": 140},
             {"author": "Quiet", "type": "scores", "test_name": "truity", **base}]
    with profiles.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["author", "type", "test_name", *TRAITS])
        writer.writeheader()
        writer.writerows(rows)

    with comments.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["author", "body", "created_utc", "subreddit", "lang", "id"])
        counter = 0

        def add(author, body, subreddit="casual", lang="en"):
            nonlocal counter
            counter += 1
            writer.writerow([author, body, 1_500_000_000 + counter, subreddit, lang, f"c{counter}"])

        for number, row in enumerate(rows):
            author = row["author"]
            amount = 3 if author == "Quiet" else 30
            for k in range(amount):
                add(author, words(number * 37 + k * 9, 8) + f" w{800 + number % 90} w{k}")
            add(author, words(number * 37, 8) + f" w{800 + number % 90} w0")  # repeats the first comment
            add(author, "[deleted]")
            add(author, "w1 w2")
            add(author, words(1, 9), lang="de")
            add(author, f"mbti {words(number, 9)}")
            add(author, words(number + 3, 9), subreddit="INTP")
            add(author, words(number + 5, 9), subreddit="Enneagram")
            add(author, "this exact sentence is posted by everyone here")
        add("Nobody", words(1, 20))  # not in the profiles
    return profiles, comments


def config_for(root, name="config", **changes):
    config = json.loads(CONFIG.read_text())
    config["budget"].update(words_per_user=100, min_usable_words=100,
                            min_selected_words=90, max_selected_words=110)
    config["decisions_approved_by"] = ["synthetic test"]
    for section, values in changes.items():
        if isinstance(values, dict):
            config[section].update(values)
        else:
            config[section] = values
    path = root / f"{name}.json"
    path.write_text(json.dumps(config))
    return path


def quietly(function, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = function(argv)
    return code, out.getvalue() + err.getvalue()


class BuilderCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profiles, self.comments = write_raw(self.root)
        self.salt = self.root / "salt"
        self.salt.write_text("0123456789abcdef0123456789abcdef\n")

    def arguments(self, command, config=None, name="m", salt=None):
        argv = [command, "--config", str(config or config_for(self.root)), "--profiles", str(self.profiles),
                "--comments", str(self.comments), "--work-dir", str(self.root / "work"),
                "--report-dir", str(self.root / f"report-{name}")]
        if command == "build":
            argv += ["--salt-file", str(salt or self.salt), "--manifest-dir", str(self.root / name)]
        return argv

    def build(self, name="m", **kwargs):
        code, output = quietly(pandora.main, self.arguments("build", name=name, **kwargs))
        self.assertEqual(code, 0, output)
        report = json.loads((self.root / f"report-{name}" / "build_report.json").read_text())
        return load_manifest(self.root / name), report, output


class BuilderTests(BuilderCase):
    def test_filters_and_funnel(self):
        manifest, report, _ = self.build()
        funnel = report["label_funnel"]
        self.assertEqual((funnel["excluded_label_type"], funnel["incomplete_big_five"], funnel["score_out_of_range"],
                          funnel["label_eligible"]), (1, 1, 1, USERS + 1))
        self.assertEqual((report["users_without_enough_text"], report["cohort"]), (1, USERS))  # "Quiet"
        removed = report["removed_from_label_eligible_users"]
        self.assertEqual(removed["personality_subreddit"], 2 * (USERS + 1))
        self.assertEqual(removed["leak_regex"], USERS + 1)
        self.assertEqual(removed["shared_between_users"], USERS + 1)
        self.assertEqual(removed["duplicate_within_user"], USERS + 1)
        for record in manifest.records:
            self.assertNotIn("this exact sentence is posted by everyone here", record.segments)
            for segment in record.segments:
                self.assertGreaterEqual(len(segment.split()), 5)
                self.assertNotIn("mbti", segment)

    def test_six_communities_is_a_config_choice(self):
        config = config_for(self.root, text={
            "personality_subreddits_file": "benchmark/configs/personality_subreddits_6_v1.json"})
        _, report, _ = self.build(config=config)
        self.assertEqual(report["removed_from_label_eligible_users"]["personality_subreddit"], USERS + 1)

    def test_word_budget_keeps_whole_comments(self):
        manifest, report, _ = self.build()
        with self.comments.open(newline="") as handle:
            originals = {row["body"] for row in csv.DictReader(handle)}
        for record in manifest.records:
            self.assertTrue(set(record.segments) <= originals)
            self.assertEqual(len(set(record.segments)), len(record.segments))
            self.assertTrue(100 <= sum(len(s.split()) for s in record.segments) <= 110)
        comments = [("a", 60, "x", 0), ("b", 60, "y", 1)]  # both together exceed the cap
        capped = pandora.select_comments(comments, "u", 1, 100, 0.10)
        self.assertLessEqual(sum(c[1] for c in capped), 110)
        self.assertGreaterEqual(sum(c[1] for c in pandora.select_comments(comments, "u", 1, 100, None)), 100)
        self.assertEqual(capped, pandora.select_comments(comments[::-1], "u", 1, 100, 0.10))

    def append_user(self, name, bodies):
        with self.profiles.open("a", newline="") as handle:
            csv.writer(handle).writerow([name, "scores", "truity", 50, 50, 50, 50, 50])
        with self.comments.open("a", newline="") as handle:
            for number, body in enumerate(bodies):
                csv.writer(handle).writerow([name, body, 1_600_000_000 + number, "casual", "en", f"{name}-{number}"])

    def test_selected_words_outside_the_range_are_excluded_before_the_split(self):
        # 160 usable words pass the minimum, but only one 80-word comment fits under the cap.
        self.append_user("LongComments", [words(1000, 80) + " first", words(1100, 80) + " second"])
        manifest, report, _ = self.build()
        self.assertEqual(report["users_outside_selected_word_range"],
                         {"total": 1, "below_minimum": 1, "above_maximum": 0})
        self.assertEqual((report["users_without_enough_text"], report["cohort"]), (1, USERS))
        self.assertEqual([len(manifest.split_records(s)) for s in ("train", "validation", "test")], [28, 6, 6])
        for record in manifest.records:
            self.assertTrue(90 <= sum(len(s.split()) for s in record.segments) <= 110)
        budget = {"min_selected_words": 900, "max_selected_words": 1100}
        for total, expected in ((899, "below_minimum"), (900, None), (1100, None), (1101, "above_maximum")):
            self.assertEqual(pandora.range_violation([("c", total, "", 0)], budget), expected)

    def test_only_exact_copies_count_as_shared_between_users(self):
        self.append_user("CopyOne", ["The Same Words Posted By Two"])
        self.append_user("CopyTwo", ["the same words posted by two"])
        users, _ = pandora.read_profiles(self.profiles, json.loads(CONFIG.read_text()))
        connection, _ = pandora.scan_comments(
            self.comments, users, json.loads(config_for(self.root).read_text()), self.root / "work")
        self.addCleanup(connection.close)
        shared = pandora.shared_texts(connection)
        kept = {name: pandora.filtered_comments(connection, name, 0, (), shared, pandora.Counter())
                for name in ("CopyOne", "CopyTwo", "Name00")}
        self.assertEqual((len(kept["CopyOne"]), len(kept["CopyTwo"])), (1, 1))  # differ in case only
        self.assertNotIn("this exact sentence is posted by everyone here", [c[2] for c in kept["Name00"]])

    def test_split_is_deterministic_stratified_and_independent_of_the_secret(self):
        first, report, _ = self.build("a")
        again, _, _ = self.build("b")
        self.assertEqual(first.content_hash, again.content_hash)
        other_salt = self.root / "salt2"
        other_salt.write_text("f" * 32)
        renamed, _, _ = self.build("c", salt=other_salt)
        text = lambda m: {r.segments: r.split for r in m.records}
        self.assertEqual(text(first), text(renamed))
        self.assertNotEqual({r.user_key for r in first.records}, {r.user_key for r in renamed.records})
        self.assertEqual([len(first.split_records(s)) for s in ("train", "validation", "test")], [28, 6, 6])
        self.assertEqual(report["comments_shared_across_splits"], 0)
        users = {f"u{i}": {"test": "t" if i < 100 else "s", "type": "x"} for i in range(200)}
        split = pandora.assign_splits(users, json.loads(CONFIG.read_text())["split"])
        for test in ("t", "s"):
            sizes = [sum(1 for u, s in split.items() if s == name and users[u]["test"] == test)
                     for name in ("train", "validation", "test")]
            self.assertTrue(all(abs(a - b) <= 1 for a, b in zip(sizes, (70, 15, 15))), sizes)

    def test_nothing_personal_is_printed_or_stored_in_the_header(self):
        manifest, report, output = self.build()
        header = (self.root / "m" / "manifest.json").read_text()
        records = (self.root / "m" / "users.jsonl").read_text()
        for text in (output, json.dumps(report), header, records):
            self.assertNotRegex(text, r"Name\d\d|Described|Nobody")
        self.assertNotRegex(output + header, r"\bw\d+ w\d+")

    def test_gates(self):
        inside = self.root / "tree"
        (inside / ".git").mkdir(parents=True)
        (inside / "salt").write_text("f" * 32)
        unapproved = config_for(self.root, name="unapproved", decisions_approved_by=[])
        for argv, message in (
                (self.arguments("build", config=unapproved), "not approved"),
                (self.arguments("build", salt=inside / "salt"), "salt file must be outside"),
                (self.arguments("build", name="tree/m"), "manifest directory must be outside")):
            code, output = quietly(pandora.main, argv)
            self.assertEqual(code, 1)
            self.assertIn(message, output)
        self.assertFalse((self.root / "m").exists())
        self.assertFalse((self.root / "work").exists())  # refused before any data is read

    def test_approve(self):
        proposed, _, _ = self.build()
        self.assertEqual(proposed.status, "proposed")
        with self.assertRaises(ManifestError):
            load_manifest(self.root / "m", expected_hash=proposed.content_hash, require_approved=True)
        argv = ["approve", "--manifest-dir", str(self.root / "m"), "--out-dir", str(self.root / "ok"),
                "--approved-by", "someone", "--expected-hash"]
        self.assertEqual(quietly(pandora.main, argv + ["0" * 64])[0], 1)
        self.assertEqual(quietly(pandora.main, argv + [proposed.content_hash])[0], 0)
        approval = json.loads((self.root / "ok" / "approval.json").read_text())
        approved = load_manifest(self.root / "ok", expected_hash=approval["approved_sha256"], require_approved=True)
        self.assertEqual(approved.records, proposed.records)

    def test_audit_is_aggregate(self):
        code, output = quietly(pandora.main, self.arguments("audit"))
        self.assertEqual(code, 0, output)
        report = json.loads((self.root / "report-m" / "audit_report.json").read_text())
        self.assertEqual(report["label_funnel"]["label_eligible"], USERS + 1)
        self.assertIn("corr_N_A", report["neuroticism_direction"]["(all)"])
        variants = report["eligible_with_100_words"]
        self.assertEqual(len(variants), 6)
        self.assertTrue(all(v["eligible_users"] == USERS for v in variants.values()))
        self.assertNotRegex(output, r"Name\d\d")

    def test_neuroticism_can_be_inverted_per_test(self):
        config = config_for(self.root, labels={"invert_neuroticism_for_tests": ["truity"]})
        plain, _ = pandora.read_profiles(self.profiles, json.loads(CONFIG.read_text()))
        flipped, _ = pandora.read_profiles(self.profiles, json.loads(config.read_text()))
        for name, user in plain.items():
            expected = 100 - user["scores"][4] if user["test"] == "truity" else user["scores"][4]
            self.assertEqual(flipped[name]["scores"][4], expected)


@unittest.skipUnless(HAS_TORCH, "torch and peft are not installed")
class CommandLineTests(BuilderCase):
    """The whole path on a tiny random encoder: build, approve, train, test, compare."""

    def setUp(self):
        super().setUp()
        from src.finetune import cli, training
        from src.finetune.artifacts import synthetic_source
        from src.finetune.model import HierarchicalTraitRegressor
        from test_chunking import FakeTokenizer
        from test_model import tiny_config

        self.cli = cli

        def regressor(directory, *, mode, head_seed, unfreeze_last_k=None, dropout=0.1, lora=None):
            torch.manual_seed(head_seed)
            model = HierarchicalTraitRegressor(tiny_config(max_position_embeddings=514), mode=mode,
                                               unfreeze_last_k=unfreeze_last_k, dropout=dropout, lora=lora)
            return model, synthetic_source("tiny")

        def tokenizer(directory):
            fake = FakeTokenizer()
            fake.pad_token_id = 1
            return fake

        for module in (cli, training):
            for name, value in (("build_production_regressor", regressor), ("load_roberta_tokenizer", tokenizer),
                                ("tokenizer_identity", lambda directory: {"kind": "fixture"})):
                patcher = mock.patch.object(module, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)

        proposed, _, _ = self.build()
        quietly(pandora.main, ["approve", "--manifest-dir", str(self.root / "m"), "--out-dir",
                               str(self.root / "ok"), "--approved-by", "t", "--expected-hash", proposed.content_hash])
        self.hash = json.loads((self.root / "ok" / "approval.json").read_text())["approved_sha256"]
        self.shared = ["--manifest-dir", str(self.root / "ok"), "--manifest-hash", self.hash,
                       "--tokenizer-dir", "unused"]

    def run_cli(self, *argv):
        return quietly(self.cli.main, [*argv])

    def train(self, mode, name=None, *extra):
        self.run_cli("train", *self.shared, "--encoder-dir", "unused", "--output-dir",
                     str(self.root / (name or mode)), "--mode", mode, "--device", "cpu", "--max-epochs", "3",
                     "--physical-batch-size", "4", *extra)
        return json.loads((self.root / (name or mode) / "summary.json").read_text())

    def test_three_variants_then_final_test(self):
        summaries = {mode: self.train(mode) for mode in ("frozen", "partial", "lora")}
        for mode, summary in summaries.items():
            self.assertEqual((summary["mode"], summary["epochs_run"]), (mode, 3))
            self.assertEqual(summary["validation"]["coverage"]["coverage_requested"], 1.0)
            self.assertAlmostEqual(summary["validation"]["macro_pearson"], summary["best_val_macro_pearson"], places=5)
            self.assertEqual(set(summary["validation"]["spearman"]), {"O", "C", "E", "A", "N", "macro"})
            self.assertIn("mae", summary["validation"]["train_mean_baseline"])
            self.assertEqual(summary["reproducibility"]["benchmark"]["manifest_sha256"], self.hash)
            self.assertFalse((self.root / mode / "test_summary.json").exists())
            self.assertNotIn("u_", json.dumps(summary["validation"]))
        common = ["--encoder-dir", "unused", "--run-dir", str(self.root / "lora"), "--device", "cpu"]
        with self.assertRaisesRegex(ValueError, "confirm-final-test"):
            self.run_cli("evaluate-test", *self.shared, *common)
        self.run_cli("evaluate-test", *self.shared, *common, "--confirm-final-test")
        test = json.loads((self.root / "lora" / "test_summary.json").read_text())
        self.assertEqual(test["test"]["coverage"]["requested"], 6)
        self.assertFalse((self.root / "lora" / "test_predictions.jsonl").exists())
        with self.assertRaisesRegex(ValueError, "once per run"):
            self.run_cli("evaluate-test", *self.shared, *common, "--confirm-final-test")
        code, table = self.run_cli("compare", *(str(self.root / m) for m in summaries))
        self.assertEqual((code, table.count("\n| ")), (0, 3))

    def test_training_does_not_open_the_test_split(self):
        from src.finetune import benchmark_adapter
        real, asked = benchmark_adapter.user_records, []

        def record(manifest, split, **kwargs):
            asked.append(split)
            return real(manifest, split, **kwargs)

        with mock.patch.object(benchmark_adapter, "user_records", record):
            self.train("frozen")
            self.run_cli("data-stats", *self.shared)
        self.assertEqual(set(asked), {"train", "validation"})

    def test_the_best_checkpoint_is_evaluated_not_the_last(self):
        from src.finetune import training
        scores, seen = iter((0.9, 0.5, 0.4, 0.3)), {}  # select the first epoch, whatever its metrics are

        def score(evaluation):
            if id(evaluation) not in seen:
                seen[id(evaluation)] = (evaluation, next(scores))
            return seen[id(evaluation)][1]

        with mock.patch.object(training.Evaluation, "selection_metric", property(score)):
            summary = self.train("partial", "best")
        self.assertEqual((summary["best_epoch"], summary["epochs_run"]), (1, 3))
        first, last = summary["history"][0], summary["history"][-1]
        self.assertNotAlmostEqual(first["val_mse"], last["val_mse"], places=4)
        squared = [v ** 2 for v in summary["validation"]["rmse"].values()]
        self.assertAlmostEqual(sum(squared) / len(squared) / 100 ** 2, first["val_mse"], places=4)

    def test_resume_after_interruption_matches(self):
        full = self.train("lora", "full")
        from src.finetune import training
        real = training.Trainer.fit
        calls = []

        def stop_after_two(trainer, *args, **kwargs):
            if len(calls) == 2:
                raise KeyboardInterrupt  # as if the job was preempted
            calls.append(1)
            return real(trainer, *args, **kwargs)

        with mock.patch.object(training.Trainer, "fit", stop_after_two), self.assertRaises(KeyboardInterrupt):
            self.train("lora", "cut")
        resumed = self.train("lora", "cut")
        self.assertEqual(resumed["history"], full["history"])
        again = self.train("lora", "cut")  # nothing left to train: the summary is rebuilt
        self.assertEqual(again["history"], full["history"])
        with self.assertRaisesRegex(ValueError, "already holds a run"):
            self.train("lora", "cut", "--resume", "never")

    def test_options_that_would_be_ignored_are_refused(self):
        for mode, option in (("frozen", "--encoder-lr"), ("lora", "--encoder-lr"), ("partial", "--lora-lr")):
            with self.subTest(mode=mode, option=option), self.assertRaises(ValueError):
                self.train(mode, "x", option, "1e-4")

    def test_spearman(self):
        values = torch.tensor([[1.0] * 5, [2.0] * 5, [2.0] * 5, [9.0] * 5])
        same = self.cli.spearman(values, values ** 3)
        self.assertAlmostEqual(same["macro"], 1.0)
        self.assertAlmostEqual(self.cli.spearman(values, -values)["O"], -1.0)

    def test_feasibility_script(self):
        from src.finetune import feasibility
        from src.finetune.model import HierarchicalTraitRegressor
        from test_model import tiny_config

        def build(directory, *, mode, head_seed, unfreeze_last_k=None, lora=None):
            config = tiny_config(vocab_size=50265, max_position_embeddings=514)
            return HierarchicalTraitRegressor(config, mode=mode, unfreeze_last_k=unfreeze_last_k, lora=lora), None

        args = feasibility.parser().parse_args(
            ["--encoder-dir", "unused", "--output", str(self.root / "f.json"), "--device", "cpu",
             "--chunks-per-user", "2", "--batch-sizes", "1", "2", "--repeats", "1"])
        with mock.patch.object(feasibility, "build_pretrained_regressor", build), \
                contextlib.redirect_stdout(io.StringIO()):
            report = feasibility.run(args)
        self.assertEqual(set(report["results"]), {"frozen", "partial", "lora"})
        self.assertEqual(report["recommendation"]["lora"]["physical_batch_size"], 2)
        self.assertTrue(all(r["fits"] for rows in report["results"].values() for r in rows))


if __name__ == "__main__":
    unittest.main()
