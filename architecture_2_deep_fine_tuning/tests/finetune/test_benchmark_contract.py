"""Manifest contract and split checks. Standard library only; synthetic records."""

import json
import tempfile
import unittest
from pathlib import Path

from src.benchmark.contract import (
    BenchmarkRecord, ManifestError, load_manifest, pseudonymize, write_manifest,
)
from src.benchmark.splits import SplitError, validate_split_rosters

SALT = b"synthetic-test-salt-only"
SECRET_TEXT, SECRET_NAME = "zebra-secret-sentence", "SyntheticRealName123"


def key(n):
    return pseudonymize(f"synthetic_user_{n}", SALT)


def record(n, split, segments=None, targets=(10.0, 20.0, 30.0, 40.0, 50.0)):
    default = (f"w{n * 10} w{n * 10 + 1} w{n * 10 + 2}", f"w{n * 10 + 3}")
    return BenchmarkRecord(key(n), split, default if segments is None else tuple(segments), targets)


def records():
    splits = ["train"] * 4 + ["validation"] * 2 + ["test"] * 2
    return [record(n, split, targets=tuple(float(10 + 7 * n + t) for t in range(5)))
            for n, split in enumerate(splits)]


DATASET = {"name": "synthetic", "version": "0",
           "sources": [{"name": "synthetic.csv", "sha256": "0" * 64}]}
PREPROCESSING = {"protocol_version": "synthetic-0", "parameters": {"words_per_user": 1000},
                 "code_version": "none"}
SPLIT = {"split_id": "s0", "method": "fixed", "seed": 0, "ratios": [0.5, 0.25, 0.25]}


def write_synthetic_manifest(directory, items=None, status="synthetic", **changes):
    values = dict(
        manifest_id="synthetic-fixture", manifest_version="1", status=status,
        dataset=DATASET if status != "synthetic" else {"name": "synthetic", "version": "0", "sources": []},
        preprocessing=PREPROCESSING,
        split=SPLIT,
    )
    return write_manifest(directory, records() if items is None else items, **{**values, **changes})


class SplitTests(unittest.TestCase):
    def rosters(self, **changes):
        return {"train": ["a", "b"], "validation": ["c"], "test": ["d"], **changes}

    def rejected(self, pattern, rosters, **kwargs):
        with self.assertRaisesRegex(SplitError, pattern):
            validate_split_rosters(rosters, **kwargs)

    def test_valid_and_optional_test(self):
        validate_split_rosters(self.rosters())
        validate_split_rosters({"train": ["a"], "validation": ["b"]}, required=("train", "validation"))

    def test_overlap_in_every_pair(self):
        self.rejected("'train' and 'validation'", self.rosters(validation=["a"]))
        self.rejected("'train' and 'test'", self.rosters(test=["b"]))
        self.rejected("'validation' and 'test'", self.rosters(test=["c"]))

    def test_spelling_variants_are_one_user(self):
        self.rejected("both", self.rosters(test=[" A "]))

    def test_duplicates_missing_empty_unknown(self):
        self.rejected("1 duplicate", self.rosters(train=["a", "a"]))
        for bad in (None, "", "  ", 5):
            self.rejected("1 missing", self.rosters(test=[bad]))
        self.rejected("empty: test", self.rosters(test=[]))
        self.rejected("unknown split", self.rosters(dev=["z"]))

    def test_error_has_no_identifiers(self):
        with self.assertRaises(SplitError) as caught:
            validate_split_rosters(self.rosters(train=[SECRET_NAME], test=[SECRET_NAME]))
        self.assertNotIn(SECRET_NAME, str(caught.exception))


class ManifestCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "manifest"


class ManifestTests(ManifestCase):
    def test_round_trip_keeps_order_and_text(self):
        items = records()
        items[0] = record(0, "train", ["line one\u2028still one segment", "שלום", ""])
        written = write_synthetic_manifest(self.directory, items)
        loaded = load_manifest(self.directory, expected_hash=written.content_hash)
        self.assertEqual(loaded.records, tuple(items))
        self.assertEqual(loaded.content_hash, written.content_hash)

    def test_unlabeled_and_empty_users_are_allowed_and_kept(self):
        items = records() + [record(20, "train", targets=None), record(21, "validation", [])]
        write_synthetic_manifest(self.directory, items)
        self.assertEqual(len(load_manifest(self.directory).records), 10)

    def rejected(self, pattern, items):
        with self.assertRaisesRegex((ManifestError, SplitError), pattern) as caught:
            write_synthetic_manifest(self.directory, items)
        self.assertNotIn(SECRET_TEXT, str(caught.exception))
        self.assertNotIn(SECRET_NAME, str(caught.exception))
        self.assertFalse(self.directory.exists())

    def test_invalid_records(self):
        base = records()
        self.rejected("pseudonymous", base + [BenchmarkRecord(SECRET_NAME, "train", (SECRET_TEXT,))])
        self.rejected("unknown split", base + [record(30, "dev", [SECRET_TEXT])])
        self.rejected("score range", base + [record(30, "train", [SECRET_TEXT], (101.0, 1, 1, 1, 1))])
        self.rejected("duplicate", base + [record(0, "train", [SECRET_TEXT])])
        self.rejected("both", base + [record(0, "test", [SECRET_TEXT])])
        self.rejected("empty: test", [r for r in base if r.split != "test"])

    def test_same_text_under_two_keys_across_splits(self):
        items = records() + [record(30, "train", [SECRET_TEXT]), record(31, "test", [SECRET_TEXT])]
        self.rejected("same full text", items)

    def edit_first_record(self, change):
        path = self.directory / "users.jsonl"
        lines = path.read_text(encoding="utf-8").split("\n")
        data = json.loads(lines[0])
        change(data)
        lines[0] = json.dumps(data)
        path.write_text("\n".join(lines), encoding="utf-8")

    def test_changed_text_or_label_breaks_the_recorded_hash(self):
        for change in (lambda d: d["segments"].append("x"), lambda d: d["targets"].update(O=99)):
            write_synthetic_manifest(self.directory)
            self.edit_first_record(change)
            with self.assertRaisesRegex(ManifestError, "records_sha256"):
                load_manifest(self.directory)

    def test_metadata_fields_are_rejected(self):
        import hashlib
        write_synthetic_manifest(self.directory)
        self.edit_first_record(lambda d: d.update(subreddit="synthetic"))
        header_path = self.directory / "manifest.json"
        header = json.loads(header_path.read_text())
        header["records_sha256"] = hashlib.sha256((self.directory / "users.jsonl").read_bytes()).hexdigest()
        header_path.write_text(json.dumps(header))
        with self.assertRaisesRegex(ManifestError, "line 1: fields must be exactly"):
            load_manifest(self.directory)

    def test_hash_covers_version_order_and_split(self):
        base = write_synthetic_manifest(self.root / "a")
        reordered = records()
        reordered[0], reordered[1] = reordered[1], reordered[0]
        moved = records()
        moved[3] = record(3, "validation", moved[3].segments, moved[3].targets)
        others = [write_synthetic_manifest(self.root / "b", reordered),
                  write_synthetic_manifest(self.root / "c", moved),
                  write_synthetic_manifest(self.root / "d", manifest_version="2")]
        self.assertEqual(len({m.content_hash for m in [base, *others]}), 4)
        self.assertEqual(base.cohort_hash(), others[0].cohort_hash())
        self.assertNotEqual(base.split_hash(), others[1].split_hash())
        with self.assertRaisesRegex(ManifestError, "differs from the expected"):
            load_manifest(self.root / "d", expected_hash=base.content_hash)

    def test_approval_and_git_rules(self):
        proposed = write_synthetic_manifest(self.directory, status="proposed", dataset=DATASET)
        with self.assertRaisesRegex(ManifestError, "not 'approved'"):
            load_manifest(self.directory, require_approved=True, expected_hash=proposed.content_hash)
        (self.root / ".git").mkdir()
        with self.assertRaisesRegex(ManifestError, "outside git"):
            write_synthetic_manifest(self.root / "real", status="proposed", dataset=DATASET)

    def test_representations_hide_keys_text_and_scores(self):
        manifest = write_synthetic_manifest(self.directory, records() + [record(30, "train", [SECRET_TEXT])])
        for value in (manifest, manifest.records, manifest.records[-1]):
            self.assertNotIn(SECRET_TEXT, repr(value))
            self.assertNotIn(key(30), repr(value))

    def test_pseudonyms(self):
        self.assertEqual(pseudonymize("Name", SALT), pseudonymize(" name ", SALT))
        self.assertNotEqual(pseudonymize("Name", SALT), pseudonymize("Name", b"another-salt-16-bytes"))
        with self.assertRaises(ValueError):
            pseudonymize("Name", b"short")


class ApprovalTests(ManifestCase):
    def test_approved_manifest_needs_a_valid_expected_hash(self):
        manifest = write_synthetic_manifest(self.directory, status="approved")
        good = manifest.content_hash
        cases = (
            ({}, "needs the approved manifest's expected_hash"),
            ({"expected_hash": None}, "needs the approved manifest's expected_hash"),
            ({"expected_hash": ""}, "64 lowercase hex"),
            ({"expected_hash": "  "}, "64 lowercase hex"),
            ({"expected_hash": good[:-1]}, "64 lowercase hex"),
            ({"expected_hash": good + "\n"}, "64 lowercase hex"),
            ({"expected_hash": good.upper()}, "64 lowercase hex"),
            ({"expected_hash": "g" * 64}, "64 lowercase hex"),
            ({"expected_hash": 0}, "64 lowercase hex"),
            ({"expected_hash": good.encode()}, "64 lowercase hex"),
            ({"expected_hash": "0" * 64}, "differs from the expected"),
        )
        for arguments, message in cases:
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ManifestError, message):
                load_manifest(self.directory, require_approved=True, **arguments)
        self.assertEqual(load_manifest(self.directory, require_approved=True, expected_hash=good).status,
                         "approved")

    def test_proposed_manifest_with_its_own_hash_is_refused(self):
        manifest = write_synthetic_manifest(self.directory, status="proposed")
        with self.assertRaisesRegex(ManifestError, "not 'approved'"):
            load_manifest(self.directory, require_approved=True, expected_hash=manifest.content_hash)


SECRET = "SECRET-VALUE-7f3a"


class HeaderTests(ManifestCase):
    def assert_rejected(self, section, field, value, status="synthetic"):
        """Rejected both when writing and when loading a hand-edited file."""
        with self.subTest(field=f"{section}.{field}" if section else field, value=repr(value)[:40]):
            good = self.root / "good"
            write_synthetic_manifest(good, status=status)
            path = good / "manifest.json"
            header = json.loads(path.read_text())
            (header[section] if section else header)[field] = value
            path.write_text(json.dumps(header))
            with self.assertRaises(ManifestError) as caught:
                load_manifest(good)
            self.assertNotIn(SECRET, str(caught.exception))
            writer = {"dataset": DATASET, "preprocessing": PREPROCESSING, "split": SPLIT}
            if section in writer:
                changes = {section: {**writer[section], field: value}}
                with self.assertRaises(ManifestError) as caught:
                    write_synthetic_manifest(self.directory, status=status, **changes)
                self.assertNotIn(SECRET, str(caught.exception))
                self.assertFalse(self.directory.exists())

    def test_reported_cases(self):
        self.assert_rejected("dataset", "sources", "not a list")
        self.assert_rejected("preprocessing", "parameters", 42)
        self.assert_rejected("preprocessing", "code_version", None)
        self.assert_rejected("split", "method", None)
        self.assert_rejected("split", "seed", "no seed")
        self.assert_rejected("split", "ratios", [-1, 2, 0])

    def test_sources(self):
        ok = {"name": "a.csv", "sha256": "a" * 64}
        for sources in (None, {}, [SECRET], [{"name": "a.csv"}], [{**ok, "extra": SECRET}],
                        [{**ok, "name": ""}], [{**ok, "name": 5}], [{**ok, "name": f"/home/{SECRET}/a.csv"}],
                        [{**ok, "name": f"C:\\{SECRET}"}], [{**ok, "sha256": SECRET}],
                        [{**ok, "sha256": "A" * 64}], [{**ok, "sha256": None}], [ok, ok]):
            self.assert_rejected("dataset", "sources", sources)
        for status in ("proposed", "approved"):
            self.assert_rejected("dataset", "sources", [], status=status)

    def test_names_and_parameters(self):
        for section, field in (("dataset", "name"), ("dataset", "version"), ("split", "split_id"),
                               ("preprocessing", "protocol_version"), ("split", "method"),
                               (None, "manifest_id"), (None, "manifest_version")):
            for value in ("", "   ", 7, True, None, [SECRET], "\ud800"):
                self.assert_rejected(section, field, value)
        for parameters in ([], SECRET, None, {"x": float("nan")}, {"x": [float("inf")]},
                           {"words_per_user": True}, {"words_per_user": 0}, {"words_per_user": 10.5},
                           {"words_per_user": SECRET}, {"seed": False}, {"seed": -1}, {"note": "\ud800"}):
            self.assert_rejected("preprocessing", "parameters", parameters)

    def test_split_numbers(self):
        for seed in (True, -1, 1.0, None, SECRET):
            self.assert_rejected("split", "seed", seed)
        for ratios in (None, 1, [], [1.0], [0.5, 0.5], [0.25] * 4, [0.7, 0.15, 0.2], [0.7, 0.3, 0.0],
                       [True, 0.5, 0.5], ["0.7", "0.15", "0.15"], [float("nan"), 0.5, 0.5],
                       [float("inf"), 0.5, 0.5], [10**400, 1, 1], {"train": 0.7}):
            self.assert_rejected("split", "ratios", ratios)

    def test_ratio_tolerance(self):
        for n, ratios in enumerate(([0.7, 0.15, 0.15], [1 / 3] * 3, [0.7, 0.15, 0.1500005])):
            write_synthetic_manifest(self.root / f"ok{n}", split={**SPLIT, "ratios": ratios})
        self.assert_rejected("split", "ratios", [0.7, 0.15, 0.15001])

    def test_counts_hash_status_and_range(self):
        for value in (True, 8.0, -1, "8", None):
            self.assert_rejected(None, "num_users", value)
        self.assert_rejected(None, "records_sha256", SECRET)
        self.assert_rejected(None, "status", [SECRET])
        for value in (True, "0", None, float("nan"), 10**400):
            self.assert_rejected("targets", "score_min", value)

    def test_writer_does_not_coerce_records_or_leak_text(self):
        cases = (
            BenchmarkRecord(key(30), "train", SECRET_TEXT),
            record(30, "train", [SECRET_TEXT], (1.0,) * 6),
            record(30, "train", [SECRET_TEXT + "\ud800"]),
        )
        for bad in cases:
            with self.assertRaises(ManifestError) as caught:
                write_synthetic_manifest(self.directory, records() + [bad])
            self.assertNotIn(SECRET_TEXT, str(caught.exception))
            self.assertFalse(self.directory.exists())


if __name__ == "__main__":
    unittest.main()
