"""Artifact verification with small fixture files, and identifier privacy."""

import dataclasses
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
except ImportError:
    raise unittest.SkipTest("torch and transformers are not installed")

from src.finetune.artifacts import (
    PINNED_ROBERTA_BASE, ArtifactSpec, ArtifactVerificationError, git_blob_sha1, verify_artifact,
)
from src.finetune.backbone import build_production_regressor
from src.finetune.dataset import UserChunkDataset, UserRecord
from test_chunking import FakeTokenizer, words

CONFIG, WEIGHTS = b'{"model_type": "roberta"}\n', b"synthetic weights " * 64


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / "config.json").write_bytes(CONFIG)
        (self.directory / "model.safetensors").write_bytes(WEIGHTS)
        self.spec = ArtifactSpec(
            "fixture", "r0", len(WEIGHTS), hashlib.sha256(WEIGHTS).hexdigest(),
            len(CONFIG), hashlib.sha1(b"blob %d\0" % len(CONFIG) + CONFIG).hexdigest())

    def rejected(self, pattern, spec=None):
        with self.assertRaisesRegex(ArtifactVerificationError, pattern):
            verify_artifact(self.directory, spec or self.spec)

    def test_matching_fixture_is_labeled_fixture(self):
        self.assertEqual(verify_artifact(self.directory, self.spec).kind, "fixture")

    def test_git_blob_id_matches_git(self):
        path = self.directory / "config.json"
        try:
            expected = subprocess.run(["git", "hash-object", "--no-filters", str(path)],
                                      capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git is not available")
        self.assertEqual(git_blob_sha1(path), expected)

    def test_one_changed_byte_in_weights(self):
        (self.directory / "model.safetensors").write_bytes(b"S" + WEIGHTS[1:])
        self.rejected("model.safetensors: checksum")

    def test_truncated_weights(self):
        (self.directory / "model.safetensors").write_bytes(WEIGHTS[:-1])
        self.rejected("model.safetensors: size")

    def test_changed_config_of_equal_size(self):
        (self.directory / "config.json").write_bytes(CONFIG.replace(b"roberta", b"robertA"))
        self.rejected("config.json: checksum")

    def test_missing_file(self):
        (self.directory / "config.json").unlink()
        self.rejected("config.json is missing")

    def test_default_is_the_pinned_backbone(self):
        with self.assertRaises(ArtifactVerificationError):
            verify_artifact(self.directory)
        self.assertEqual(PINNED_ROBERTA_BASE.revision, "e2da8e2f811d1448a5b465c236feacd80ffbac7b")
        self.assertEqual(PINNED_ROBERTA_BASE.weights_bytes, 498_818_054)

    def test_production_builder_rejects_other_files(self):
        with self.assertRaises(ArtifactVerificationError):
            build_production_regressor(self.directory, mode="frozen", head_seed=0)


class PrivacyTests(unittest.TestCase):
    def test_user_id_is_hidden_but_accessible(self):
        secret = "SyntheticRealName123"
        record = UserRecord(secret, [words(0, 3)], [1, 2, 3, 4, 5])
        dataset = UserChunkDataset([record], FakeTokenizer(), 16)
        for value in (record, dataset[0], [record, dataset[0]]):
            self.assertNotIn(secret, repr(value))
            self.assertNotIn(secret, str(value))
        self.assertEqual((record.user_id, dataset[0].user_id), (secret, secret))
        self.assertEqual(dataclasses.asdict(record)["user_id"], secret)


if __name__ == "__main__":
    unittest.main()
