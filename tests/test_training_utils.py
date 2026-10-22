import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from training.update_counter import UpdateCounter
from training.seed import set_seed
from training.loop import finite_step, ModelEMA, build_optimizer
from training.checkpoint import save_last
from baselines.adapters.native import NativeTrainingAdapter, bhsr_loss
from baselines.adapters.objectives import SSFNRTraining
from baselines.source import verify_source


ROOT = Path(__file__).resolve().parents[1]


class TinyTraining(nn.Module):
    def __init__(self):
        super().__init__(); self.weight = nn.Parameter(torch.tensor(1.0))

    def training_loss(self, batch, completed_updates):
        return (self.weight*batch["x"]-batch["target"]).square().mean()


class TrainingTests(unittest.TestCase):
    def test_skip_does_not_spend_budget(self):
        counter = UpdateCounter(2); counter.record(False); counter.record(True)
        self.assertEqual((counter.completed, counter.skipped), (1, 1))
        counter.record(True); self.assertTrue(counter.done)
        with self.assertRaises(ValueError): counter.record(True)

    def test_nonfinite_loss_does_not_change_weights(self):
        model = TinyTraining(); optimizer = torch.optim.Adam(model.parameters(), lr=.1)
        success, _ = finite_step(model, optimizer, dict(x=torch.tensor(float("nan")), target=torch.tensor(0.)), 0)
        self.assertFalse(success); self.assertEqual(float(model.weight.detach()), 1.)

    def test_finite_gradient_updates_once(self):
        model = TinyTraining(); optimizer = torch.optim.Adam(model.parameters(), lr=.1)
        success, _ = finite_step(model, optimizer, dict(x=torch.tensor(1.), target=torch.tensor(0.)), 0, clip=.5)
        self.assertTrue(success); self.assertLess(float(model.weight.detach()), 1.)
        self.assertEqual(int(optimizer.state[model.weight]["step"]), 1)

    def test_reproducible_random_generators(self):
        set_seed(0); a, b = np.random.rand(3), torch.rand(3)
        set_seed(0); np.testing.assert_array_equal(a, np.random.rand(3)); self.assertTrue(torch.equal(b, torch.rand(3)))

    def test_ema_updates_float_and_integer_buffers(self):
        model = TinyTraining(); model.register_buffer("count", torch.tensor(1))
        ema = ModelEMA(model, .5)
        with torch.no_grad(): model.weight.fill_(3.); model.count.fill_(2)
        ema.update(model)
        self.assertEqual(float(ema.shadow["weight"]), 2.)
        self.assertEqual(int(ema.shadow["count"]), 2)
        self.assertEqual(ema.updates, 1)

    def test_atomic_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            save_last(folder, dict(successful_updates=10000, value=torch.tensor(4.)))
            state = torch.load(Path(folder)/"last.pt", weights_only=True)
            self.assertEqual(state["successful_updates"], 10000)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["last.pt"])

    def test_each_learning_recipe_has_its_own_optimizer(self):
        count = 0
        for p in (ROOT/"configs/baselines").glob("*.json"):
            spec = json.loads(p.read_text())
            if spec.get("family") == "traditional": continue
            optimizer = build_optimizer(TinyTraining(), spec)
            self.assertEqual(optimizer.param_groups[0]["lr"], spec["offline_phases"][0]["optimizer"]["lr"])
            self.assertEqual(spec["successful_optimizer_updates"], 10000)
            self.assertEqual(spec["seed"], 0); self.assertEqual(spec["effective_batch_size"], 1)
            count += 1
        self.assertEqual(count, 9)

    def test_native_methods_do_not_fall_back_to_generic_l1(self):
        for method in ("ddif", "emr_diff", "ssfnr"):
            with self.assertRaises(TypeError): NativeTrainingAdapter(method, nn.Identity())

    def test_bhsr_switch_changes_only_declared_gradient_weight(self):
        target = torch.zeros(1, 2, 8, 8); stages = [target+1, target+2]; auxiliary = target+1
        before = bhsr_loss(stages, auxiliary, target, 1999)
        after = bhsr_loss(stages, auxiliary, target, 2000)
        self.assertGreater(float(after), float(before))

    def test_coefficient_objective_keeps_native_units(self):
        target = torch.ones(1, 3, 4, 4)*.5
        def prepare(lr, ms): return torch.zeros(1, 2, 4, 4), torch.ones(1, 3, 2)/3
        model = SSFNRTraining(nn.Identity(), prepare)
        value = model.training_loss(target, target, target)
        self.assertAlmostEqual(float(value), 127.5)

    def test_source_commit_and_content_checks(self):
        spec = json.loads((ROOT/"baselines/sources.json").read_text())["psrt"]
        with tempfile.TemporaryDirectory() as d:
            with patch("baselines.source.subprocess.run", return_value=SimpleNamespace(stdout="wrong")):
                with self.assertRaises(ValueError): verify_source("psrt", d)
            with patch("baselines.source.subprocess.run", return_value=SimpleNamespace(stdout=spec["commit"])):
                with self.assertRaises(ValueError): verify_source("psrt", d)


if __name__ == "__main__":
    unittest.main()
