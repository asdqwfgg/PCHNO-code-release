import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pchno.protocol import MAINLINE_METHOD, load_config, synthetic_config_path
from pchno.records import normalized_visible_record
from pchno.harmonics import infer_fixed_reference
from pchno.inversion import reference_map_terms
from pchno.models import ThreeChannelFNO, load_three_channel_model, checkpoint_description
from pchno.parameterization import build_kl_basis, covariance_action, load_kl_basis, save_kl_basis
from pchno.physics import new_source_response, observation_wells, p3_well, synthesize_head_series
from pchno.pipeline import invert_record
from pchno.training import task_loss


class PCHNOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        cls.config = load_config(synthetic_config_path(), bounded=True)
        cls.command = np.array([0.32, 0.55, 0.83])
        cls.omega = cls.command * np.array([1.008, 0.991, 1.007])
        cls.cq = np.array([0.17 + 0.05j, -0.11 + 0.07j, 0.09 - 0.04j])
        rng = np.random.default_rng(73)
        cls.response = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        time = np.cumsum(rng.uniform(0.9, 1.1, 61))
        pump = (np.exp(1j * time[:, None] * cls.omega) @ cls.cq).real + 0.12 + 0.001 * time
        heads = synthesize_head_series(cls.cq, cls.response, cls.omega, time)
        pump_mask = np.ones(len(time), dtype=bool)
        pump_mask[8:11] = False
        pump[~pump_mask] = np.nan
        head_mask = np.ones_like(heads, dtype=bool)
        head_mask[0, 13:15] = False
        head_mask[1, 25] = False
        heads[~head_mask] = np.nan
        cls.record = {
            "timestamps_s": time,
            "omega_command_rad_s": cls.command,
            "q_obs_m3s": pump,
            "q_cmd_m3s": np.zeros_like(pump),
            "h_obs_m": heads,
            "pump_mask": pump_mask,
            "head_mask": head_mask,
            "Sigma_q": np.linspace(0.01, 0.02, len(time)),
            "Sigma_h": np.linspace(0.04, 0.06, len(time)),
        }
        cls.locations = np.array([(w.x / 8, w.y / 8) for w in observation_wells(cls.config)])
        cls.basis = build_kl_basis(cls.config, rank=3)
        cls.support = {
            "method": MAINLINE_METHOD,
            "centers_rad_s": cls.command.tolist(),
            "train_delta": [-0.03, 0, 0.03],
        }
        cls.norm = {
            name: {
                "ln_t_mean": 0.1 + 0.05 * i,
                "ln_t_std": 0.4 + 0.02 * i,
                "scale_omegas": (cls.command[i] * np.exp(cls.support["train_delta"])).tolist(),
                "complex_field_scale": [1, 2, 3],
                "complex_well_scale": [2, 3, 4],
            }
            for i, name in enumerate(ThreeChannelFNO.names)
        }
        cls.arch = cls.config["model"]["fno"]

    def model(self):
        return ThreeChannelFNO(
            self.support, self.norm, self.arch, domain_length=8, diffusivity_reference=1
        )

    def test_preprocessing(self):
        record = normalized_visible_record(self.record)
        np.testing.assert_equal(record["q_obs_m3s"][~record["pump_mask"]], 0)
        front = infer_fixed_reference(record, self.config)
        pump, head = front["pump_estimate"], front["head_estimate"]
        np.testing.assert_allclose(pump.omegas_rad_s, self.omega, atol=1e-10)
        np.testing.assert_allclose(pump.coefficients_m3s, self.cq, atol=1e-9)
        np.testing.assert_allclose(head.coefficients_m, self.response * self.cq, atol=1e-9)
        expected = np.stack((self.response.real, self.response.imag), axis=-1).ravel()
        np.testing.assert_allclose(front["fixed_reference"].observation.pack(), expected, atol=1e-8)
        self.assertTrue(front["accepted_tone_mask"].all())
        for invalid in (np.zeros(61), record["timestamps_s"][::-1], np.full(61, np.nan)):
            with self.assertRaises(ValueError):
                infer_fixed_reference({**record, "timestamps_s": invalid}, self.config)
        with self.assertRaises(ValueError):
            normalized_visible_record({**record, "head_mask": np.ones_like(record["h_obs_m"]) * 2})

    def test_fno(self):
        model = self.model()
        identity = {"support": self.support, "scene_id": self.config["physics"]["scene_id"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, name in enumerate(model.names):
                (root / name).mkdir()
                torch.save(
                    {
                        "run_identity": {
                            "identity": identity,
                            "channel": i,
                            "task": "frequency",
                            "architecture": self.arch,
                            "physical_config": self.config["physics"],
                        },
                        "epoch": 0,
                        "updates": 0,
                        "best_metric": 1.0,
                        "normalization": self.norm[name],
                        "status": "SYNTHETIC",
                        "model": model.channels[name].state_dict(),
                    },
                    root / name / "best.pt",
                )
            (root / "model.json").write_text(
                json.dumps(checkpoint_description(root)), encoding="utf-8"
            )
            loaded, _ = load_three_channel_model(root / "model.json", self.config, "cpu")
            with self.assertRaises(ValueError):
                load_three_channel_model(root / "model.json", self.config, "cpu", formal=True)
        for key, expected in model.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], expected)
        weights = [channel.core.lift.weight for channel in loaded.channels.values()]
        self.assertEqual(len({weight.data_ptr() for weight in weights}), 3)
        self.assertFalse(torch.equal(weights[0], weights[1]))
        field = torch.full((2, 1, 8, 8), 0.2, requires_grad=True)
        condition = loaded.channels["low"].channels(field, torch.tensor(self.omega[0]))
        self.assertEqual(condition.shape, (2, 5, 8, 8))
        self.assertAlmostEqual(
            float(condition[0, 3, 0, 0]), np.log(self.omega[0] / self.command[0]), places=6
        )
        self.assertGreater(float(condition[0, 4, 0, 0]), 0)
        loaded.requires_grad_(False)
        pred = loaded(field, self.omega)
        self.assertEqual(pred.shape, (2, 3, 2, 8, 8))
        self.assertTrue(torch.isfinite(pred).all())
        for i, name in enumerate(loaded.names):
            (gradient,) = torch.autograd.grad(pred[:, i].square().sum(), field, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.norm()), 0.0)
            self.assertAlmostEqual(
                float(loaded.channels[name].ln_t_mean), self.norm[name]["ln_t_mean"]
            )
            self.assertAlmostEqual(
                float(loaded.channels[name].ln_t_std), self.norm[name]["ln_t_std"]
            )
        pred.square().sum().backward()
        self.assertGreater(float(field.grad.norm()), 0)
        self.assertTrue(all(p.grad is None for p in loaded.parameters()))

    def test_forward_training_loss(self):
        model = self.model().channels["low"]
        batch = {
            "field": torch.zeros((2, 1, 8, 8)),
            "omega": torch.full((2,), float(self.command[0])),
            "target": torch.ones((2, 2, 8, 8)),
            "wells": torch.ones((2, 3, 2)),
        }
        loss = task_loss(
            model,
            batch,
            self.norm["low"],
            torch.ones((8, 8), dtype=torch.bool),
            torch.as_tensor(self.locations, dtype=torch.float32),
            backward=True,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.core.lift.weight.grad.norm()), 0)

    def test_kl(self):
        basis = self.basis
        self.assertEqual(basis.vectors.shape, (64, 3))
        self.assertEqual(basis.reconstruct(np.zeros(3)).shape, (1, 8, 8))
        np.testing.assert_allclose(
            basis.reconstruct(np.zeros(3)), self.config["physics"]["transmissivity"]["mean"]
        )
        np.testing.assert_allclose(basis.vectors.T @ basis.vectors, np.eye(3), atol=1e-12)
        for vector, eigenvalue in zip(basis.vectors.T, basis.eigenvalues):
            np.testing.assert_allclose(
                covariance_action(self.config, vector), eigenvalue * vector, atol=1e-12
            )
        alpha = np.array([0.3, -0.2, 0.7])
        np.testing.assert_allclose(basis.project(basis.reconstruct(alpha))[0], alpha, atol=1e-12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "basis.npz"
            save_kl_basis(path, basis)
            restored = load_kl_basis(path)
            np.testing.assert_array_equal(restored.vectors, basis.vectors)
            np.testing.assert_array_equal(restored.eigenvalues, basis.eigenvalues)
            self.assertEqual(restored.mean, basis.mean)

    def test_map(self):
        front = infer_fixed_reference(self.record, self.config)
        fixed = front["fixed_reference"]
        observed, lower, _ = fixed.subset(np.arange(3))
        covariance = fixed.residual_covariance
        self.assertTrue(np.all(np.linalg.eigvalsh(covariance) > 0))
        np.testing.assert_allclose(lower @ lower.T, covariance, atol=1e-12)
        self.assertGreater(np.linalg.norm(covariance - np.diag(np.diag(covariance))), 0)
        model = self.model()
        fields = []
        for network in model.channels.values():
            network.register_forward_pre_hook(lambda _, args: fields.append(args[0]))
        terms = reference_map_terms(model, self.basis, front, self.config, self.locations)
        alpha = torch.tensor([0.2, -0.3, 0.4], requires_grad=True)
        value = terms["objective"](alpha)
        self.assertEqual(len(fields), 3)
        self.assertTrue(all(field is fields[0] for field in fields))
        field = terms["reconstruct"](alpha)
        np.testing.assert_allclose(
            field.detach()[0, 0], self.basis.reconstruct(alpha.detach())[0], atol=1e-6
        )
        predicted = (
            model.pack_wells(field, terms["omega"], self.locations)[0].detach().double().numpy()
        )
        residual = observed - predicted
        self.assertAlmostEqual(
            float(value), 0.5 * residual @ np.linalg.solve(covariance, residual), places=9
        )
        (value + 0.5 * alpha.square().sum()).backward()
        self.assertTrue(torch.isfinite(alpha.grad).all())
        self.assertGreater(float((alpha.grad - alpha).norm()), 0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.parameters()))

    def test_end_to_end(self):
        model = self.model()
        initial_weights = {key: value.clone() for key, value in model.state_dict().items()}
        front, result = invert_record(
            self.record, model, self.basis, self.config, physical_replay=True
        )
        self.assertEqual(result["objective_history_stages"], ["INITIAL", "ADAM", "LBFGS"])
        self.assertEqual((result["next_adam"], result["next_lbfgs"]), (1, 1))
        self.assertLess(result["best_objective"], result["objective_history"][0, 0])
        self.assertGreater(float(result["alpha"].norm()), 0)
        prior = self.basis.prior(result["alpha"].numpy())
        self.assertAlmostEqual(result["best_record"][4], prior)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, initial_weights[key]))
        self.assertEqual(result["predicted_transfer"].shape, (3, 3, 2))
        field = result["estimated_Y"]
        self.assertEqual(field.shape, (8, 8))
        omega = front["pump_estimate"].omegas_rad_s
        wells = observation_wells(self.config)
        central, _ = new_source_response(self.config, field, p3_well(self.config), wells, omega)
        shifted, _ = new_source_response(self.config, field, wells[0], wells, omega)
        np.testing.assert_array_equal(central, result["physics"]["transfer_wells"].T)
        self.assertTrue(np.isfinite(shifted).all())
        self.assertFalse(np.allclose(shifted, central))
