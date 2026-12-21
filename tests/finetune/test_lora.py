"""F2 (LoRA) tests on tiny random encoders and synthetic users."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import torch
    import peft  # noqa: F401
except ImportError:
    raise unittest.SkipTest("torch and peft are not installed")

from transformers import RobertaModel

from src.finetune import lora as lora_module
from src.finetune import training
from src.finetune.artifacts import synthetic_source
from src.finetune.checkpointing import BEST_NAME, LAST_NAME, CheckpointError, load_checkpoint
from src.finetune.collator import UserBatchCollator
from src.finetune.config import DEFAULT_LORA_LR, TrainingConfig
from src.finetune.lora import LoraSettings, adapter_modules
from src.finetune.model import HierarchicalTraitRegressor
from src.finetune.normalization import ScoreNormalizer
from src.finetune.training import (
    Trainer, TrainingError, build_optimizer, evaluate, load_model_weights, parameter_groups, train_one_group,
)
from synthetic_experiment import (
    MAX_FRACTION_OF_MEAN_BASELINE, overfit_config, run, synthetic_dataset, tiny_model as configured_model,
)
from test_model import ENCODER, HEAD, batch_of, tiny_config, tiny_model

CPU = torch.device("cpu")
BLOCKS, HIDDEN, RANK = 3, 32, 8
ADAPTED = [f"encoder.layer.{i}.attention.self.{name}" for i in range(BLOCKS) for name in ("query", "value")]
LORA_COUNT = len(ADAPTED) * 2 * HIDDEN * RANK
SOURCE = synthetic_source("tiny")


def f2(**settings):
    return tiny_model("lora", lora=LoraSettings(**settings) if settings else None)


def parameters(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def predict(model, batch):
    model.eval()
    with torch.no_grad():
        return model(**batch.model_inputs())


def step(model, optimizer, data):
    collator, normalizer = UserBatchCollator(1, supervised=True), ScoreNormalizer()
    batch = collator([data[i] for i in range(4)])
    model.train()
    gradients = {}
    hooks = [p.register_hook(lambda g, n=name: gradients.__setitem__(n, g.clone()))
             for name, p in model.named_parameters() if p.requires_grad]
    train_one_group(model, optimizer, torch.amp.GradScaler("cpu", enabled=False), [batch],
                    [normalizer.normalize(batch.targets)], clip_norm=1.0, device=CPU)
    for hook in hooks:
        hook.remove()
    return gradients


class InjectionTests(unittest.TestCase):
    def test_exactly_the_intended_modules_are_adapted(self):
        model = f2()
        self.assertEqual(list(adapter_modules(model.encoder)), ADAPTED)
        self.assertEqual(model.adapted_modules, tuple(ADAPTED))
        for name, module in adapter_modules(model.encoder).items():
            self.assertEqual(tuple(module.lora_A["default"].weight.shape), (RANK, HIDDEN), name)
            self.assertEqual(tuple(module.lora_B["default"].weight.shape), (HIDDEN, RANK), name)
            self.assertEqual((module.scaling["default"], module.lora_dropout["default"].p), (2.0, 0.05))
        self.assertIsInstance(model.encoder, RobertaModel)  # not wrapped
        self.assertEqual([n for n, _ in model.head.named_modules() if "lora" in n], [])

    def test_counts_and_what_is_trainable(self):
        model = f2()
        report = model.parameter_report()
        self.assertEqual(report["total"], ENCODER + HEAD + LORA_COUNT)
        self.assertEqual(report["frozen_encoder"], ENCODER)
        self.assertEqual(report["frozen"], ENCODER)
        self.assertEqual(report["trainable_lora"], LORA_COUNT)
        self.assertEqual(report["trainable_encoder"], LORA_COUNT)
        self.assertEqual(report["trainable_head"], HEAD)
        self.assertEqual(report["trainable_total"], LORA_COUNT + HEAD)
        self.assertAlmostEqual(report["trainable_percent"], 100 * (LORA_COUNT + HEAD) / report["total"])
        self.assertEqual(report["adapted_modules"], [f"encoder.{name}" for name in ADAPTED])
        for name, p in model.named_parameters():
            self.assertEqual(p.requires_grad, ".lora_" in name or name.startswith("head."), name)

    def test_base_weights_are_unchanged_by_injection(self):
        frozen, model = tiny_model().state_dict(), f2().state_dict()
        for name, value in frozen.items():
            renamed = name if name in model else name.replace(".weight", ".base_layer.weight").replace(
                ".bias", ".base_layer.bias")
            self.assertTrue(torch.equal(value, model[renamed]), name)

    def test_other_modes_are_untouched(self):
        for mode, k in (("frozen", None), ("partial", 2)):
            model = tiny_model(mode, k)
            self.assertFalse(any("lora" in name or "base_layer" in name for name in model.state_dict()))
            report = model.parameter_report()
            self.assertEqual((report["trainable_lora"], report["adapted_modules"]), (0, []))
            self.assertEqual(report["total"], ENCODER + HEAD)

    def test_other_rank_and_targets(self):
        model = f2(r=4, target_modules=("key",))
        self.assertEqual(model.parameter_report()["trainable_lora"], BLOCKS * 2 * HIDDEN * 4)

    def test_invalid_settings(self):
        for changes in (dict(r=0), dict(r=True), dict(r=2.0), dict(alpha=0), dict(dropout=1.0), dict(dropout=-0.1),
                        dict(dropout=float("nan")), dict(target_modules=()), dict(target_modules="query"),
                        dict(target_modules=("query", "query"))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                LoraSettings(**changes)
        for target in ("dense", "pooler", "lm_head", "Query"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "unsupported"):
                LoraSettings(target_modules=("query", target))
        with self.assertRaisesRegex(ValueError, "hidden size"):
            f2(r=HIDDEN + 1)
        with self.assertRaisesRegex(ValueError, "only valid with mode='lora'"):
            tiny_model("frozen", lora=LoraSettings())
        self.assertEqual(LoraSettings(target_modules=["value", "query"]), LoraSettings())

    def test_adapted_encoder_cannot_be_reused(self):
        encoder = f2().encoder
        for mode in ("frozen", "lora"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "already carries adapters"):
                HierarchicalTraitRegressor(encoder, mode=mode)

    def test_wrong_injection_is_detected(self):
        real = lora_module.adapter_modules
        with mock.patch.object(lora_module, "adapter_modules", lambda e: dict(list(real(e).items())[:-1])), \
                self.assertRaisesRegex(RuntimeError, "PEFT adapted"):
            f2()


class ForwardTests(unittest.TestCase):
    def test_new_f2_equals_f0_and_f1(self):
        batch = batch_of(0, 1, 2)
        frozen, model = tiny_model(), f2()
        for name, value in frozen.head.state_dict().items():
            self.assertTrue(torch.equal(value, model.head.state_dict()[name]), name)
        expected = predict(frozen, batch)
        self.assertEqual(tuple(expected.shape), (3, 5))
        torch.testing.assert_close(predict(model, batch), expected, rtol=0, atol=1e-6)
        torch.testing.assert_close(predict(tiny_model("partial", 2), batch), expected, rtol=0, atol=1e-6)

    def test_adapter_initialization_does_not_move_the_random_state(self):
        tiny_model()
        after_frozen = torch.get_rng_state()
        f2()
        self.assertTrue(torch.equal(torch.get_rng_state(), after_frozen))

    def test_train_and_eval_states(self):
        model = f2()
        model.train()
        dropouts = [m.lora_dropout["default"] for m in adapter_modules(model.encoder).values()]
        self.assertTrue(all(d.training for d in dropouts))
        self.assertTrue(model.head.training and model.head.dropout.training)
        base = [m for n, m in model.encoder.named_modules()
                if isinstance(m, torch.nn.Dropout) and "lora_dropout" not in n]
        self.assertTrue(base)
        self.assertFalse(any(m.training for m in base))
        model.eval()
        self.assertFalse(any(m.training for m in model.modules()))

    def test_adapter_dropout_acts_only_in_training(self):
        model, batch = tiny_model("lora", dropout=0.0, lora=LoraSettings(dropout=0.5)), batch_of(0, 1, 2)
        with torch.no_grad():
            for module in adapter_modules(model.encoder).values():
                module.lora_B["default"].weight.fill_(0.05)  # a zero B would hide the dropout
        model.train()
        torch.manual_seed(0)
        with torch.no_grad():
            self.assertFalse(torch.equal(model(**batch.model_inputs()), model(**batch.model_inputs())))
        self.assertTrue(torch.equal(predict(model, batch), predict(model, batch)))

    def test_inputs_are_still_validated(self):
        model, batch = f2(), batch_of(0, 1)
        with self.assertRaises(ValueError):
            model(**{**batch.model_inputs(), "content_token_count": batch.content_token_count + 1})


class BackwardTests(unittest.TestCase):
    def test_gradients_and_updates(self):
        config = overfit_config("lora", weight_decay=0.01)
        model, data = configured_model(config), synthetic_dataset(4)
        optimizer, before = build_optimizer(model, config), parameters(model)
        first = step(model, optimizer, data)
        a = [n for n in first if ".lora_A." in n]
        b = [n for n in first if ".lora_B." in n]
        self.assertEqual((len(a), len(b)), (len(ADAPTED), len(ADAPTED)))
        self.assertEqual(set(first), {n for n, p in model.named_parameters() if p.requires_grad})
        # B starts at zero, so at the first step only B (and the head) can learn.
        self.assertTrue(all(float(first[n].abs().sum()) == 0 for n in a))
        self.assertTrue(all(float(first[n].abs().sum()) > 0 for n in b))
        self.assertGreater(float(first["head.linear.weight"].abs().sum()), 0)
        second = step(model, optimizer, data)
        self.assertTrue(all(float(second[n].abs().sum()) > 0 for n in a + b))
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.assertFalse(torch.equal(p, before[name]), name)
            else:
                self.assertIsNone(p.grad, name)
                self.assertTrue(torch.equal(p, before[name]), name)

    def test_optimizer_groups(self):
        config = overfit_config("lora", lora_lr=1e-4, head_lr=1e-3, weight_decay=0.01)
        model = configured_model(config)
        groups = parameter_groups(model, config)
        self.assertEqual([(g["name"], g["lr"], g["weight_decay"]) for g in groups],
                         [("lora_decay", 1e-4, 0.01), ("head_decay", 1e-3, 0.01), ("head_no_decay", 1e-3, 0.0)])
        ids = [id(p) for g in groups for p in g["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters() if p.requires_grad})
        self.assertEqual(len(groups[0]["params"]), 2 * len(ADAPTED))


class ConfigTests(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        config = TrainingConfig(mode="lora")
        self.assertEqual((config.lora_r, config.lora_alpha, config.lora_dropout, config.lora_target_modules,
                          config.lora_lr, config.head_lr),
                         (8, 16, 0.05, ("query", "value"), DEFAULT_LORA_LR, 1e-3))
        self.assertEqual(DEFAULT_LORA_LR, 1e-4)
        self.assertEqual(TrainingConfig.from_dict(config.to_dict()), config)
        self.assertEqual(config.lora_settings(), LoraSettings())

    def test_lora_options_are_not_silently_ignored(self):
        for name, value in (("lora_r", 8), ("lora_alpha", 16), ("lora_dropout", 0.0),
                            ("lora_target_modules", ("query",)), ("lora_lr", 1e-4)):
            for mode, k in (("frozen", None), ("partial", 2)):
                with self.subTest(name=name, mode=mode), self.assertRaisesRegex(ValueError, name):
                    TrainingConfig(mode=mode, unfreeze_last_k=k, **{name: value})
        for changes in (dict(unfreeze_last_k=2), dict(unfreeze_last_k=0), dict(encoder_lr=5e-5), dict(lora_r=0),
                        dict(lora_lr=0.0), dict(lora_target_modules=("dense",))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TrainingConfig(mode="lora", **changes)

    def test_older_settings_still_load(self):
        old = {k: v for k, v in TrainingConfig().to_dict().items() if not k.startswith("lora_")}
        self.assertEqual(TrainingConfig.from_dict(old), TrainingConfig())

    def test_model_and_config_must_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            for model in (tiny_model(), f2(alpha=8), f2(target_modules=("query",))):
                with self.subTest(mode=model.mode), self.assertRaisesRegex(TrainingError, "disagree"):
                    Trainer(model, TrainingConfig(mode="lora"), source=SOURCE, pad_token_id=1,
                            checkpoint_dir=directory)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.train = synthetic_dataset(10)
        self.val = synthetic_dataset(6, offset=400, seed=1)

    def trainer(self, name="run", mode="lora", device="cpu", **changes):
        # Both dropouts are on, so resuming must also restore the random state.
        values = dict(dropout=0.2, max_epochs=4, effective_batch_size=4, physical_batch_size=3,
                      head_lr=1e-2, weight_decay=0.01)
        if mode == "lora":
            values.update(lora_dropout=0.2, lora_lr=1e-2)
        config = overfit_config(mode, **{**values, **changes})
        return Trainer(configured_model(config), config, source=SOURCE, pad_token_id=1,
                       checkpoint_dir=self.root / name, device=device)

    def check_train_and_resume(self, device, **changes):
        self.trainer("run", device=device, **changes).fit(self.train, self.val, stop_after_epochs=2)
        resumed = self.trainer("run", device=device, **changes)
        result = resumed.fit(self.train, self.val, resume=True)
        self.assertEqual(len(result.history), 4)
        self.assertLess(result.history[-1]["train_mse"], result.history[0]["train_mse"])
        self.assertTrue(all(p.dtype == torch.float32 for p in resumed.model.parameters()))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is not available")
    def test_mps_train_and_resume(self):
        self.check_train_and_resume("mps")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_fp16_train_and_resume(self):
        self.check_train_and_resume("cuda", precision="fp16")

    def test_reload_gives_identical_predictions(self):
        trainer = self.trainer()
        result = trainer.fit(self.train, self.val)
        batch = batch_of(0, 1, 2)
        for name in (BEST_NAME, LAST_NAME):
            saved = load_checkpoint(self.root / "run" / name)
            self.assertEqual({k for k in saved["model"] if ".lora_" in k},
                             {k for k in trainer.model.state_dict() if ".lora_" in k})
            self.assertEqual(saved["environment"]["peft"], peft.__version__)
            self.assertEqual(saved["provenance"]["lora"], {
                "r": 8, "alpha": 16, "dropout": 0.2, "target_modules": ["query", "value"],
                "adapted_modules": ADAPTED})
        other = f2(dropout=0.2)
        load_model_weights(other, self.root / "run" / LAST_NAME, source=SOURCE)
        self.assertTrue(torch.equal(predict(other, batch), predict(trainer.model, batch)))
        best = f2(dropout=0.2)
        load_model_weights(best, self.root / "run" / BEST_NAME, source=SOURCE)
        again = evaluate(best, self.val, collator=trainer.collator, normalizer=trainer.normalizer,
                         batch_size=3, device=CPU)
        self.assertEqual(again.selection_metric, result.best_score)
        # The adapters were trained and survive the reload.
        fresh = f2(dropout=0.2).state_dict()
        for key in (k for k in fresh if ".lora_" in k):
            self.assertFalse(torch.equal(best.state_dict()[key], fresh[key]), key)

    def test_resume_equals_uninterrupted_run(self):
        full = self.trainer("full")
        full_result = full.fit(self.train, self.val)
        self.trainer("split").fit(self.train, self.val, stop_after_epochs=2)
        torch.manual_seed(987654)
        resumed = self.trainer("split")
        result = resumed.fit(self.train, self.val, resume=True)
        self.assertEqual(result.history, full_result.history)
        for name, value in parameters(full.model).items():
            self.assertTrue(torch.equal(value, parameters(resumed.model)[name]), name)

    def test_resume_refuses_other_adaptation(self):
        self.trainer().fit(self.train, self.val, stop_after_epochs=1)
        for changes, message in (
                (dict(lora_r=4), "config.lora_r"), (dict(lora_alpha=8), "config.lora_alpha"),
                (dict(lora_target_modules=("query",)), "config.lora_target_modules"),
                (dict(lora_lr=5e-3), "config.lora_lr"), (dict(mode="frozen"), "config.mode"),
                (dict(mode="partial"), "config.mode")):
            with self.subTest(changes=changes), self.assertRaisesRegex(CheckpointError, message):
                self.trainer(**changes).fit(self.train, self.val, resume=True)

    def test_loading_into_another_architecture_is_refused(self):
        self.trainer().fit(self.train, self.val, stop_after_epochs=1)
        last = self.root / "run" / LAST_NAME
        others = {"lora": [f2(dropout=0.2, alpha=8), f2(dropout=0.2, r=4), f2(dropout=0.05),
                           f2(dropout=0.2, target_modules=("query",))],
                  "mode": [tiny_model(), tiny_model("partial", 2)]}
        for difference, models in others.items():
            for model in models:
                before = parameters(model)
                with self.assertRaisesRegex(CheckpointError, difference):
                    load_model_weights(model, last, source=SOURCE)
                for name, value in parameters(model).items():
                    self.assertTrue(torch.equal(value, before[name]), name)
        with self.assertRaisesRegex(CheckpointError, "source"):
            load_model_weights(f2(dropout=0.2), last, source=synthetic_source("another"))
        with self.assertRaises(RuntimeError):  # the raw state dict does not fit F0 either
            tiny_model().load_state_dict(load_checkpoint(last)["model"])

    def test_frozen_checkpoints_gain_no_new_fields(self):
        self.trainer(mode="frozen").fit(self.train, self.val, stop_after_epochs=1)
        saved = load_checkpoint(self.root / "run" / LAST_NAME)
        self.assertNotIn("lora", saved["provenance"])
        self.assertNotIn("peft", saved["environment"])
        self.assertEqual(saved["environment"], training.environment(CPU))


class TrainingTests(unittest.TestCase):
    def test_tiny_overfit(self):
        with tempfile.TemporaryDirectory() as directory:
            out = run("lora", directory)
        self.assertLess(out["fit"].mse, MAX_FRACTION_OF_MEAN_BASELINE * out["baseline_mse"])
        adapters = {name for name in out["trainable"] if ".lora_" in name}
        self.assertEqual(len(adapters), 2 * len(ADAPTED))
        self.assertTrue(adapters <= out["changed"])
        self.assertEqual(out["changed"], out["trainable"])  # no frozen weight moved

    def test_adapters_alone_reduce_the_error(self):
        """The head can fit these users by itself, so here the head is fixed."""
        config = overfit_config("lora")
        model, data = configured_model(config), synthetic_dataset(4)
        model.head.requires_grad_(False)
        optimizer = build_optimizer(model, config)
        batch = UserBatchCollator(1, supervised=True)([data[i] for i in range(4)])
        target, head = ScoreNormalizer().normalize(batch.targets), parameters(model.head)

        def error():
            return float((predict(model, batch) - target).square().mean())

        before = error()
        for _ in range(100):
            step(model, optimizer, data)
        self.assertLess(error(), 0.5 * before)
        for name, value in parameters(model.head).items():
            self.assertTrue(torch.equal(value, head[name]), name)


if __name__ == "__main__":
    unittest.main()
