"""Model tests on tiny, randomly initialized encoders. No pretrained weights.

Tolerance for comparing forward passes: absolute 1e-5 (float32, CPU).
"""

import os
import socket
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    from transformers import RobertaConfig, RobertaModel
except ImportError:
    raise unittest.SkipTest("torch and transformers are not installed")

from src.finetune.collator import UserBatchCollator, create_position_ids
from src.finetune.dataset import UserChunkDataset, UserRecord
from src.finetune.model import HierarchicalTraitRegressor
from src.finetune.pooling import masked_mean_pool, weighted_user_pool
from src.finetune.roberta_tokenizer import UnsafeEncodingError, load_roberta_tokenizer
from test_chunking import FakeTokenizer, words

PAD = 1
ATOL = 1e-5
# Encoder: embeddings 34144 + 3 blocks of 8544. Head: LayerNorm 64 + Linear 165.
ENCODER, BLOCK, HEAD = 59776, 8544, 229


def tiny_config(**changes):
    values = dict(vocab_size=1000, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                  intermediate_size=64, max_position_embeddings=64, type_vocab_size=1,
                  pad_token_id=PAD, bos_token_id=0, eos_token_id=2)
    return RobertaConfig(**{**values, **changes})


def tiny_model(mode="frozen", k=None, **kwargs):
    torch.manual_seed(1234)
    return HierarchicalTraitRegressor(tiny_config(), mode=mode, unfreeze_last_k=k, **kwargs)


def dataset():
    records = [UserRecord("synthetic_0", [words(0, 3)]),
               UserRecord("synthetic_1", [words(10, 40), words(60, 2)]),
               UserRecord("synthetic_2", [words(100, 9), words(120, 9)])]
    return UserChunkDataset(records, FakeTokenizer(), 16)


def batch_of(*indices):
    data = dataset()
    return UserBatchCollator(PAD, supervised=False)([data[i] for i in indices])


def step(model):
    """One optimizer step over ALL parameters, so freezing alone must protect the frozen ones."""
    batch = batch_of(0, 1, 2)
    target = torch.arange(15, dtype=torch.float32).reshape(3, 5) / 10
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.train()
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(model(**batch.model_inputs()), target).backward()
    optimizer.step()
    return before


class ModelTests(unittest.TestCase):
    def predict(self, model, batch):
        model.eval()
        with torch.no_grad():
            return model(**batch.model_inputs())

    def assert_close(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=ATOL)

    def assert_frozen_unchanged(self, model, before):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)

    def test_m01_m02_shape_and_finite(self):
        output = self.predict(tiny_model(), batch_of(0, 1, 2))
        self.assertEqual(tuple(output.shape), (3, 5))
        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_m03_varied_batches(self):
        model = tiny_model()
        for indices in ((0,), (1,), (2, 0), (1, 2, 0)):
            batch = batch_of(*indices)
            self.assertEqual(tuple(self.predict(model, batch).shape), (len(indices), 5))

    def test_m03b_matches_manual_hierarchy(self):
        model, batch = tiny_model(), batch_of(0, 1, 2)
        output = self.predict(model, batch)
        with torch.no_grad():
            rows = []
            for row in range(batch.input_ids.shape[0]):
                n = int(batch.attention_mask[row].sum())
                hidden = model.encoder(input_ids=batch.input_ids[row, :n][None]).last_hidden_state[0]
                rows.append(hidden[batch.pooling_mask[row, :n].bool()].mean(dim=0))
            users = []
            for user in range(3):
                owned = (batch.chunk_to_user == user).nonzero().flatten().tolist()
                weights = batch.content_token_count[owned].float()
                users.append((torch.stack([rows[i] for i in owned]) * weights[:, None]).sum(0) / weights.sum())
            expected = model.head(torch.stack(users))
        self.assert_close(output, expected)

    def test_m04_batched_equals_individual(self):
        model = tiny_model("partial", 2)
        together = self.predict(model, batch_of(0, 1, 2))
        alone = torch.cat([self.predict(model, batch_of(i)) for i in range(3)])
        self.assert_close(together, alone)
        self.assert_close(together, self.predict(model, batch_of(0, 1, 2)))

    def test_m05_padding_invariance(self):
        model, batch = tiny_model(), batch_of(0, 1)
        inputs = batch.model_inputs()
        pad = lambda t, value: torch.nn.functional.pad(t, (0, 7), value=value)
        model.eval()
        with torch.no_grad():
            base = model(**inputs)
            for filler in (PAD, 999):
                longer = dict(inputs, input_ids=pad(batch.input_ids, filler),
                              attention_mask=pad(batch.attention_mask, 0),
                              pooling_mask=pad(batch.pooling_mask, 0))
                self.assert_close(model(**longer), base)

    def test_m06_position_ids_match_native(self):
        model, batch = tiny_model(), batch_of(0, 1, 2)
        explicit = create_position_ids(batch.attention_mask, PAD, 64)
        native = model.encoder.embeddings.create_position_ids_from_input_ids(batch.input_ids, PAD)
        self.assertTrue(torch.equal(explicit, native))
        model.eval()
        with torch.no_grad():
            args = dict(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
            self.assert_close(model.encoder(position_ids=explicit, **args).last_hidden_state,
                              model.encoder(**args).last_hidden_state)

    def test_m06b_maximum_length_and_overflow(self):
        model = tiny_model()
        ids = torch.full((1, 62), 5)
        mask = torch.ones_like(ids)
        pooling = mask.clone()
        args = dict(chunk_to_user=torch.tensor([0]), content_token_count=torch.tensor([62]), num_users=1)
        self.assertEqual(tuple(model(ids, mask, pooling, **args).shape), (1, 5))
        longer = torch.full((1, 63), 5)
        args["content_token_count"] = torch.tensor([63])
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            model(longer, torch.ones_like(longer), torch.ones_like(longer), **args)

    def test_m07_f0_encoder_frozen_and_in_eval(self):
        model = tiny_model()
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        for mode in (True, False, True):
            model.train(mode)
            self.assertFalse(any(m.training for m in model.encoder.modules()))
            self.assertEqual(model.head.training, mode)

    def test_m08_m09_f0_step(self):
        model = tiny_model()
        before = step(model)
        for name, p in model.head.named_parameters():
            self.assertTrue(bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0), name)
            self.assertFalse(torch.equal(p, before[f"head.{name}"]), name)
        self.assert_frozen_unchanged(model, before)

    def test_m10_f1_unfreezes_only_final_blocks(self):
        for k in (1, 2, 3):
            model = tiny_model("partial", k)
            trainable = {n for n, p in model.encoder.named_parameters() if p.requires_grad}
            prefixes = tuple(f"encoder.layer.{i}." for i in range(3 - k, 3))
            expected = {n for n, _ in model.encoder.named_parameters() if n.startswith(prefixes)}
            self.assertEqual(trainable, expected)

    def test_m11_m12_m13_f1_step(self):
        for k in (1, 2):
            with self.subTest(k=k):
                model = tiny_model("partial", k)
                before = step(model)
                for name, p in model.named_parameters():
                    if p.requires_grad:
                        self.assertTrue(bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum() > 0), name)
                        self.assertFalse(torch.equal(p, before[name]), name)
                self.assert_frozen_unchanged(model, before)

    def test_m14_dropout_policy(self):
        model = tiny_model("partial", 2)
        for mode in (True, False, True):
            model.train(mode)
            self.assertFalse(model.encoder.embeddings.training)
            self.assertFalse(model.encoder.encoder.layer[0].training)
            for index in (1, 2):
                self.assertTrue(all(m.training is mode for m in model.encoder.encoder.layer[index].modules()))
            self.assertEqual(model.head.dropout.training, mode)
        self.assertEqual(model.head.dropout.p, 0.1)
        batch = batch_of(0, 1)
        model.train()
        torch.manual_seed(0)
        first = model(**batch.model_inputs())
        self.assertFalse(torch.equal(first, model(**batch.model_inputs())))
        frozen = tiny_model(dropout=0.0).train()
        self.assertTrue(torch.equal(frozen(**batch.model_inputs()), frozen(**batch.model_inputs())))

    def test_m15_parameter_counts(self):
        for mode, k, encoder in (("frozen", None, 0), ("partial", 1, BLOCK), ("partial", 2, 2 * BLOCK),
                                 ("partial", 3, 3 * BLOCK)):
            report = tiny_model(mode, k).parameter_report()
            self.assertEqual(report["total"], ENCODER + HEAD)
            self.assertEqual(report["trainable_encoder"], encoder)
            self.assertEqual(report["trainable_head"], HEAD)
            self.assertEqual(report["frozen"], ENCODER - encoder)
            self.assertAlmostEqual(report["trainable_percent"], 100 * (encoder + HEAD) / (ENCODER + HEAD))
            self.assertEqual(len(report["trainable_layers"]), (k or 0) + 2)

    def test_m16_invalid_configurations(self):
        bad = [("partial", None), ("partial", 0), ("partial", 4), ("partial", -1), ("partial", 1.0),
               ("partial", True), ("frozen", 1), ("adapter", None), ("lora", 1), ("lora", 0)]
        for mode, k in bad:
            with self.subTest(mode=mode, k=k), self.assertRaises(ValueError):
                HierarchicalTraitRegressor(tiny_config(), mode=mode, unfreeze_last_k=k)
        with self.assertRaises(ValueError):
            tiny_model(dropout=1.0)
        with self.assertRaises(ValueError):
            HierarchicalTraitRegressor(RobertaModel(tiny_config()), mode="frozen")
        with self.assertRaises(TypeError):
            HierarchicalTraitRegressor(torch.nn.Linear(2, 2), mode="frozen")

    def test_m16b_inconsistent_inputs_rejected(self):
        model, batch = tiny_model(), batch_of(0, 1)
        inputs = batch.model_inputs()
        for change in (dict(content_token_count=batch.content_token_count + 1),
                       dict(input_ids=batch.input_ids + 1000),
                       dict(pooling_mask=torch.ones_like(batch.pooling_mask))):
            with self.subTest(changed=list(change)), self.assertRaises(ValueError):
                model(**{**inputs, **change})

    def test_m19_padding_id_at_attended_position_rejected(self):
        model, batch = tiny_model(), batch_of(0, 1)
        for column in (0, 2):  # BOS and a content token
            input_ids = batch.input_ids.clone()
            input_ids[0, column] = PAD
            with self.subTest(column=column), self.assertRaises(UnsafeEncodingError):
                model(**{**batch.model_inputs(), "input_ids": input_ids})
        self.assertTrue(bool((batch.input_ids[batch.attention_mask == 0] == PAD).any()))
        self.predict(model, batch)  # trailing padding stays valid

    def test_m17_real_tokenizer_end_to_end(self):
        directory = Path(os.environ.get("TRAITSCOPE_ROBERTA_DIR",
                                        "~/.cache/traitscope-arch2/roberta-base")).expanduser()
        try:
            tokenizer = load_roberta_tokenizer(directory)
        except FileNotFoundError:
            if os.environ.get("TRAITSCOPE_REQUIRE_ROBERTA") == "1":
                raise
            self.skipTest("RoBERTa tokenizer files are not available")
        records = [UserRecord("synthetic_0", ["I enjoy quiet mornings. " * 200, "A <pad> literal."], [1, 2, 3, 4, 5]),
                   UserRecord("synthetic_1", ["שלום, this is synthetic \U0001F331"], [5, 4, 3, 2, 1])]
        data = UserChunkDataset(records, tokenizer, 512)
        batch = UserBatchCollator(tokenizer.pad_token_id, supervised=True)([data[0], data[1]])
        self.assertGreater(batch.input_ids.shape[0], 2)
        self.assertEqual(batch.input_ids.shape[1], 512)
        self.assertEqual(int(batch.content_token_count.sum()),
                         sum(data[i].chunking.total_content_tokens for i in range(2)))
        torch.manual_seed(1234)
        model = HierarchicalTraitRegressor(
            tiny_config(vocab_size=50265, max_position_embeddings=514), mode="partial", unfreeze_last_k=2)
        output = self.predict(model, batch)
        self.assertEqual(tuple(output.shape), (2, 5))
        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_m18_no_downloads(self):
        def refuse(*args, **kwargs):
            raise AssertionError("download attempted")

        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "getaddrinfo", refuse), \
                mock.patch.object(RobertaModel, "from_pretrained", refuse):
            self.predict(tiny_model("partial", 1), batch_of(0, 1))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available on this machine")
    def test_mps_smoke(self):
        model, batch = tiny_model("partial", 1), batch_of(0, 1, 2)
        expected = self.predict(model, batch)
        model.to("mps")
        actual = self.predict(model, batch.to("mps"))
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1e-4)
        model.train()
        model(**batch.to("mps").model_inputs()).sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                self.assertTrue(bool(torch.isfinite(p.grad).all()))


if __name__ == "__main__":
    unittest.main()
