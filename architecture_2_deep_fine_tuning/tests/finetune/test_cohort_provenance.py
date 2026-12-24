"""Coverage denominators, strict cohorts, adapter and checkpoint identity."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import transformers  # noqa: F401
except ImportError:
    raise unittest.SkipTest("torch and transformers are not installed")

from src.benchmark.contract import TRAIT_ORDER, ManifestError
from src.benchmark.splits import SplitError
from src.finetune import training
from src.finetune.artifacts import (
    ArtifactVerificationError, SourceIdentity, synthetic_source, tokenizer_identity,
)
from src.finetune.benchmark_adapter import BenchmarkAccessError, build_dataset, user_records
from src.finetune.checkpointing import CheckpointError, load_checkpoint
from src.finetune.collator import UserBatchCollator
from src.finetune.config import TrainingConfig
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.normalization import ScoreNormalizer
from src.finetune.training import CohortError, Trainer, TrainingError, evaluate, production_run, resolve_cohort
from synthetic_experiment import overfit_config, synthetic_dataset, tiny_model
from test_benchmark_contract import key, record, records, write_synthetic_manifest
from test_chunking import FakeTokenizer, words
from test_model import PAD

CPU = torch.device("cpu")
TOKENIZER = {"kind": "fixture", "files": {"vocab.json": "0"}}
LABEL = [10, 20, 30, 40, 50]


class PadTokenizer(FakeTokenizer):
    pad_token_id = PAD


def mixed_dataset(**kwargs):
    """Two usable users, then one of each exclusion kind."""
    items = [UserRecord("ok_a", [words(0, 3)], LABEL), UserRecord("ok_b", [words(10, 4)], [50, 40, 30, 20, 10]),
             UserRecord("no_text", [""], LABEL), UserRecord("no_label", [words(20, 3)]),
             UserRecord("nothing", ["  "])]
    return UserChunkDataset(items, FakeTokenizer(), 16, **kwargs)


def run_evaluation(model, data, **kwargs):
    return evaluate(model, data, collator=UserBatchCollator(PAD, supervised=True),
                    normalizer=ScoreNormalizer(), batch_size=2, device=CPU, **kwargs)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model(overfit_config("frozen"))

    def test_both_denominators(self):
        report = run_evaluation(self.model, mixed_dataset()).coverage_report()
        self.assertEqual(report["excluded"],
                         {"not_in_dataset": 0, "no_content_and_label": 1, "no_content": 1, "no_label": 1})
        self.assertEqual((report["requested"], report["eligible"], report["predicted"], report["failed"]),
                         (5, 2, 2, 0))
        self.assertEqual((report["coverage_eligible"], report["coverage_requested"]), (1.0, 0.4))

    def test_requested_users_missing_from_the_dataset_count(self):
        result = run_evaluation(self.model, mixed_dataset(), requested_ids=["ok_a", "no_label", "absent"])
        report = result.coverage_report()
        self.assertEqual((report["requested"], report["eligible"], report["outside_request"]), (3, 1, 3))
        self.assertEqual(report["excluded"]["not_in_dataset"], 1)
        self.assertAlmostEqual(report["coverage_requested"], 1 / 3)

    def test_roster_survives_filtering(self):
        data = mixed_dataset(roster=("ok_a", "ok_b", "no_text", "no_label", "nothing", "filtered_earlier"))
        self.assertEqual(run_evaluation(self.model, data).coverage_report()["excluded"]["not_in_dataset"], 1)

    def test_strict_rejects_unapproved_exclusions(self):
        with self.assertRaises(CohortError) as caught:
            run_evaluation(self.model, mixed_dataset(), strict=True)
        self.assertIn("3 unapproved", str(caught.exception))
        for name in ("no_text", "nothing", "ok_a"):
            self.assertNotIn(name + "'", str(caught.exception))
        approved = {"no_text", "no_label", "nothing"}
        result = run_evaluation(self.model, mixed_dataset(), strict=True, approved_exclusions=approved)
        self.assertEqual(result.coverage_requested, 0.4)
        with self.assertRaisesRegex(CohortError, "outside the request"):
            resolve_cohort(mixed_dataset(), ["ok_a"], strict=True, approved_exclusions=approved)

    def test_bad_requests(self):
        for requested in ([], ["ok_a", "ok_a"], [""], [None]):
            with self.assertRaises(CohortError):
                resolve_cohort(mixed_dataset(), requested)
        with self.assertRaisesRegex(CohortError, "no eligible"):
            run_evaluation(self.model, mixed_dataset(), requested_ids=["no_label"])

    def test_non_finite_predictions(self):
        with torch.no_grad():
            self.model.head.linear.bias[2] = float("inf")
        report = run_evaluation(self.model, mixed_dataset()).coverage_report()
        self.assertEqual((report["predicted"], report["failed"], report["coverage_requested"]), (0, 2, 0.0))
        with self.assertRaisesRegex(CohortError, "no finite prediction"):
            run_evaluation(self.model, mixed_dataset(), strict=True,
                           approved_exclusions={"no_text", "no_label", "nothing"})


class Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def manifest(self, name="m", items=None, **changes):
        return write_synthetic_manifest(self.root / name, items, **changes)

    def datasets(self, manifest, tokenizer=None, identity=TOKENIZER, max_length=16):
        return [build_dataset(manifest, split, tokenizer or FakeTokenizer(), max_length,
                              tokenizer_identity=identity) for split in ("train", "validation")]

    def trainer(self, name="run", **kwargs):
        config = overfit_config("frozen", max_epochs=2, effective_batch_size=4, physical_batch_size=2)
        return Trainer(tiny_model(config), config, source=synthetic_source("tiny"), pad_token_id=PAD,
                       checkpoint_dir=self.root / name, **kwargs)


class AdapterTests(Case):
    def test_records_become_datasets_in_order(self):
        manifest = self.manifest(items=records() + [record(20, "train", targets=None)])
        train, validation = self.datasets(manifest)
        self.assertEqual([train[i].user_id for i in range(len(train))], [key(n) for n in (0, 1, 2, 3, 20)])
        self.assertEqual(train[0].segments, manifest.records[0].segments)
        self.assertEqual(train[0].target, manifest.records[0].targets)
        self.assertEqual((train.split, validation.split, len(train.roster)), ("train", "validation", 5))
        self.assertIsNone(train[4].target)

    def test_trait_order_is_one_definition(self):
        from src.finetune.dataset import TRAIT_ORDER as used
        self.assertIs(used, TRAIT_ORDER)

    def test_test_split_needs_an_explicit_statement(self):
        manifest = self.manifest()
        with self.assertRaises(BenchmarkAccessError):
            user_records(manifest, "test")
        self.assertEqual(len(user_records(manifest, "test", final_evaluation=True)), 2)

    def test_trainer_refuses_test_data_and_wrong_split_roles(self):
        manifest = self.manifest()
        train, validation = self.datasets(manifest)
        test = build_dataset(manifest, "test", FakeTokenizer(), 16, tokenizer_identity=TOKENIZER,
                             final_evaluation=True)
        for pair in ((train, test), (test, validation), (validation, train)):
            with self.assertRaisesRegex(TrainingError, "train split for fitting"):
                self.trainer().fit(*pair)

    def test_score_range_must_match_the_manifest(self):
        data = self.datasets(self.manifest(score_max=120.0))
        with self.assertRaisesRegex(TrainingError, "score range"):
            self.trainer().fit(*data)


class LeakageTests(Case):
    def test_overlap_through_excluded_users(self):
        """The shared user has no label in one set and no text in the other."""
        base = synthetic_dataset(4)
        other = synthetic_dataset(3, offset=400)
        for shared_train, shared_val in ((UserRecord("x", [words(0, 3)]), UserRecord("x", [""], LABEL)),
                                         (UserRecord("x", [""]), UserRecord("X ", [""]))):
            train = UserChunkDataset([UserRecord("t", [words(1, 3)], LABEL), shared_train], FakeTokenizer(), 16)
            val = UserChunkDataset([UserRecord("v", [words(7, 3)], LABEL), shared_val], FakeTokenizer(), 16)
            with self.assertRaisesRegex(SplitError, "1 users are in both"):
                self.trainer().fit(train, val)
        with self.assertRaisesRegex(SplitError, "'train' and 'test'"):
            self.trainer().fit(base, other, reserved_rosters={"test": [base[0].user_id]})
        self.assertEqual(list((self.root / "run").iterdir()), [])


class ProvenanceTests(Case):
    def saved_run(self, data):
        self.trainer().fit(*data, stop_after_epochs=1)

    def refused(self, data, pattern, **kwargs):
        with self.assertRaisesRegex(CheckpointError, pattern):
            self.trainer(**kwargs).fit(*data, resume=True)

    def test_contents(self):
        manifest = self.manifest()
        self.saved_run(self.datasets(manifest))
        saved = load_checkpoint(self.root / "run" / "last.pt")
        provenance, environment = saved["provenance"], saved["environment"]
        benchmark = provenance["benchmark"]
        self.assertEqual(benchmark["manifest_sha256"], manifest.content_hash)
        self.assertEqual(benchmark["cohort_sha256"], manifest.cohort_hash())
        self.assertEqual(benchmark["dataset"]["version"], "0")
        self.assertEqual(benchmark["preprocessing"]["protocol_version"], "synthetic-0")
        self.assertEqual((provenance["target_order"], provenance["config"]["seed"]), (list("OCEAN"), 13))
        self.assertEqual(provenance["tokenizer"], TOKENIZER)
        for name in ("python", "torch", "transformers", "tokenizers", "device"):
            self.assertIn(name, environment)
        text = repr((provenance, environment, saved["history"]))
        for forbidden in ("u_", "w10 ", "user_"):
            self.assertNotIn(forbidden, text)

    def test_same_experiment_resumes(self):
        data = self.datasets(self.manifest())
        self.saved_run(data)
        self.assertEqual(len(self.trainer().fit(*data, resume=True).history), 2)

    def test_changed_experiments_are_refused(self):
        self.saved_run(self.datasets(self.manifest()))
        label, text, order, member = records(), records(), records(), records()
        label[0] = record(0, "train", label[0].segments, (99.0, 1, 1, 1, 1))
        text[0] = record(0, "train", ["w1 w2"], text[0].targets)
        order[0], order[1] = order[1], order[0]
        member[0] = record(40, "train", member[0].segments, member[0].targets)
        for name, items in (("label", label), ("text", text), ("order", order), ("member", member)):
            self.refused(self.datasets(self.manifest(name, items)), "benchmark")
        self.refused(self.datasets(self.manifest("v2", manifest_version="2")), "benchmark")
        self.refused(self.datasets(self.manifest(), identity={"kind": "fixture"}), "tokenizer")
        self.refused(self.datasets(self.manifest(), max_length=12), "data")

    def test_fingerprint_alone_sees_text_labels_masks_and_members(self):
        def dataset(user="a", text=words(0, 6), label=LABEL, max_length=16):
            return UserChunkDataset([UserRecord(user, [text], label)], FakeTokenizer(), max_length)

        variants = [dataset(), dataset(user="b"), dataset(text=words(1, 6)), dataset(label=[0] * 5),
                    dataset(max_length=6)]
        self.assertEqual(len({training.data_fingerprint(d) for d in variants}), len(variants))

        class Masked:
            """Same token IDs, one pooling position switched off."""
            max_sequence_length = 16

            def __len__(self):
                return 1

            def __getitem__(self, index):
                example = dataset()[0]
                chunk = example.chunking.chunks[0]
                object.__setattr__(chunk, "pooling_mask", (0,) * len(chunk))
                return example

        self.assertNotEqual(training.data_fingerprint(Masked()), training.data_fingerprint(dataset()))

    def test_environment_change_needs_permission(self):
        data = self.datasets(self.manifest())
        self.saved_run(data)
        other = {**training.environment(CPU), "torch": "0.0.0"}
        with mock.patch.object(training, "environment", return_value=other):
            self.refused(data, "environment.torch")
            result = self.trainer().fit(*data, resume=True, allow_environment_change=True)
        self.assertEqual(len(result.history), 2)

    def test_old_checkpoint_format_is_refused(self):
        data = self.datasets(self.manifest())
        self.saved_run(data)
        path = self.root / "run" / "last.pt"
        payload = torch.load(path, weights_only=True)
        torch.save({**payload, "format_version": 1}, path)
        self.refused(data, "unknown format")

    def test_strict_run_cannot_resume_as_lenient(self):
        data = self.datasets(self.manifest())
        self.trainer(strict_cohort=True).fit(*data, stop_after_epochs=1)
        self.refused(data, "strict_cohort")

    def test_strict_trainer_needs_a_manifest(self):
        with self.assertRaisesRegex(TrainingError, "benchmark manifest"):
            self.trainer(strict_cohort=True).fit(synthetic_dataset(4), synthetic_dataset(3, offset=400))

    def test_strict_trainer_rejects_an_unlabeled_cohort_member(self):
        data = self.datasets(self.manifest(items=records() + [record(20, "train", targets=None)]))
        with self.assertRaisesRegex(CohortError, "no_label=1"):
            self.trainer(strict_cohort=True).fit(*data)
        result = self.trainer(strict_cohort=True, approved_exclusions={key(20)}).fit(*data)
        self.assertEqual(result.cohorts["train"]["requested"], 5)


class ProductionRunTests(Case):
    """The strict wiring, with the file checks replaced; they have their own tests."""

    def start(self, manifest, expected=..., directory="m"):
        config = TrainingConfig(max_epochs=1, effective_batch_size=4, physical_batch_size=2)
        fake_model = tiny_model(overfit_config("frozen", dropout=0.1))
        source = SourceIdentity("pinned", "m", "r", "w", "c")
        with mock.patch.object(training, "tokenizer_identity", return_value=TOKENIZER), \
                mock.patch.object(training, "load_roberta_tokenizer", return_value=PadTokenizer()), \
                mock.patch.object(training, "build_production_regressor", return_value=(fake_model, source)):
            return production_run(
                config, manifest_dir=self.root / directory,
                expected_manifest_hash=manifest.content_hash if expected is ... else expected,
                encoder_dir="unused",
                tokenizer_dir="unused", checkpoint_dir=self.root / "run", device="cpu",
                max_sequence_length=16)

    def test_approved_manifest_runs_without_touching_test(self):
        run = self.start(self.manifest(status="approved"))
        self.assertTrue(run.trainer.strict_cohort)
        self.assertEqual((run.train.split, run.validation.split), ("train", "validation"))
        self.assertEqual(run.fit().history[0]["val_coverage"]["coverage_requested"], 1.0)

    def test_unapproved_or_unexpected_manifest(self):
        with self.assertRaisesRegex(ManifestError, "not 'approved'"):
            self.start(self.manifest(status="proposed"))
        with self.assertRaisesRegex(ManifestError, "differs from the expected"):
            self.start(self.manifest("other", status="approved"), expected="0" * 64, directory="other")

    def test_missing_or_malformed_hash_cannot_start_a_run(self):
        manifest = self.manifest(status="approved")
        for expected, message in ((None, "needs the approved"), ("", "64 lowercase"), ("abc", "64 lowercase")):
            with self.subTest(expected=expected), self.assertRaisesRegex(ManifestError, message):
                self.start(manifest, expected=expected)
        self.assertFalse((self.root / "run").exists())


class TokenizerIdentityTests(Case):
    def test_pinned_and_fixture(self):
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            (self.root / name).write_text(name)
        self.assertEqual(tokenizer_identity(self.root, pinned=False)["kind"], "fixture")
        with self.assertRaisesRegex(ArtifactVerificationError, "differs from the pinned"):
            tokenizer_identity(self.root)
        (self.root / "merges.txt").unlink()
        with self.assertRaisesRegex(ArtifactVerificationError, "missing"):
            tokenizer_identity(self.root, pinned=False)


if __name__ == "__main__":
    unittest.main()
