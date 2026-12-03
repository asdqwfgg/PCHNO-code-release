from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import test_core
from pchno.data import commanded_pumping, endpoint_excluded_time_grid, label_physical_contract
from pchno.common import file_sha256
from pchno.harmonics import design_matrix, infer_fixed_reference, infer_head_harmonics
from pchno.inversion import optimize_whitened
from pchno.models import load_three_channel_model, checkpoint_description, dev_validation_contract
from pchno.parameterization import (
    load_formal_kl_basis,
    save_kl_basis,
    validate_nested_inverse_basis,
)
from pchno.physics import (
    new_source_geometry,
    observation_wells,
    reference_frequency_response,
    regional_transfer_system,
    simulate_p3_transfer,
)
from pchno.protocol import (
    canonical_splits,
    validate_splits,
    load_config,
    mainline_dev_scope,
    mainline_support,
    declaration_digest,
    validate_inverse_route,
)
from pchno.training import training_mainline_cli, task_normalization
from pchno.records import visible_record


class ValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_core.PCHNOTest.setUpClass()
        cls.fixture = test_core.PCHNOTest()
        cls.config = cls.fixture.config

    def test_gls_with_noise_drift_and_frequency_derivatives(self):
        base = self.fixture.record
        rng = np.random.default_rng(486)
        for noise, drift in [(0.0, 0.0), (0.002, 0.0), (0.002, 0.003)]:
            with self.subTest(noise=noise, drift=drift):
                time = base["timestamps_s"]
                head = (
                    base["h_obs_m"] + rng.normal(0.0, noise, base["h_obs_m"].shape) + drift * time
                )
                dense = np.diag(base["Sigma_h"]) + 0.003 * np.exp(
                    -np.abs(time[:, None] - time[None, :])
                )
                record = {**base, "h_obs_m": head, "Sigma_h": dense}
                front = infer_fixed_reference(record, self.config)
                omega = front["pump_estimate"].omegas_rad_s
                estimate = front["head_estimate"]
                np.testing.assert_allclose(omega, self.fixture.omega, atol=1e-10)
                selected = record["head_mask"][0]
                matrix = design_matrix(time[selected], omega)
                covariance = dense[np.ix_(selected, selected)]
                precision_design = np.linalg.solve(covariance, matrix)
                normal = matrix.T @ precision_design
                beta = np.linalg.solve(normal, precision_design.T @ head[0, selected])
                np.testing.assert_allclose(
                    estimate.coefficients_m[0], beta[2:5] - 1j * beta[5:], atol=1e-11
                )
                np.testing.assert_allclose(
                    estimate.coefficient_covariance[0], np.linalg.inv(normal), atol=1e-12
                )

                def packed(angular_frequency):
                    fit = infer_head_harmonics(
                        head, time, record["head_mask"], angular_frequency, dense
                    )
                    z = fit.coefficients_m
                    return np.stack((z.real, z.imag), axis=-1).ravel()

                epsilon = 5e-5
                derivative = [
                    (
                        packed(omega * np.exp(epsilon * direction))
                        - packed(omega * np.exp(-epsilon * direction))
                    )
                    / (2 * epsilon)
                    for direction in np.eye(3)
                ]
                np.testing.assert_allclose(
                    estimate.log_frequency_jacobian,
                    np.column_stack(derivative),
                    atol=2e-6,
                    rtol=2e-5,
                )
                fixed = front["fixed_reference"]
                observed, lower, _ = fixed.subset(np.arange(3))
                self.assertIs(lower, fixed.residual_cholesky)
                self.assertTrue(np.isfinite(observed).all())
                np.testing.assert_allclose(lower @ lower.T, fixed.residual_covariance, atol=1e-12)
                self.assertFalse(
                    np.array_equal(
                        fixed.residual_covariance, fixed.observation.covariance_real_imag
                    )
                )

    def test_reject_malformed_observations(self):
        record = self.fixture.record
        bad_head = record["h_obs_m"].copy()
        bad_head[0, 0] = np.inf
        bad_masks = record["pump_mask"].astype(int)
        bad_masks[0] = 2
        indefinite = np.eye(len(bad_masks)) * -1
        for label, change, message in (
            ("frequency", {"omega_command_rad_s": [0.5, 0.3, 0.8]}, "ordered positive"),
            ("dimensions", {"h_obs_m": record["h_obs_m"].T}, "record shapes"),
            ("nonfinite", {"h_obs_m": bad_head}, "nonfinite observed head"),
            ("mask", {"pump_mask": bad_masks}, "observation mask"),
            ("covariance", {"Sigma_h": indefinite}, "positive definite"),
            ("hidden truth", {"omega_executed_rad_s": self.fixture.omega}, "HIDDEN_TRUTH"),
        ):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, message):
                infer_fixed_reference({**record, **change}, self.config)

    def test_condition_identity_checks_record_generation_metadata(self):
        config = deepcopy(self.config)
        field = 9
        wells = np.array([(well.x, well.y) for well in observation_wells(config)])
        omega = self.fixture.command
        time = endpoint_excluded_time_grid(
            omega,
            config["time"]["selected_analysis_cycles"],
            config["time"]["selected_fastest_period_samples"],
        )
        rate = config["physics"]["pumping"]["rate_m3s"]
        q = commanded_pumping(time, omega, rate)
        head_scale = 0.2
        stats = {
            "split": "train",
            "test_accessed": False,
            "h_ref_m": head_scale,
            "provenance": "FIXTURE",
        }
        measured = {
            "timestamps_s": time,
            "q_obs_m3s": q,
            "q_cmd_m3s": q,
            "h_obs_m": np.ones((len(wells), len(time))),
            "pump_mask": np.ones_like(time, bool),
            "head_mask": np.ones((len(wells), len(time)), bool),
            "omega_command_rad_s": omega,
            "head_reference_m": head_scale,
            "dt_nominal_s": time[1],
            "Sigma_q": np.full(
                len(time), (config["protocol"]["declared_pump_noise_fraction"] * rate) ** 2
            ),
            "Sigma_h": np.full(
                len(time), (config["protocol"]["declared_head_noise_fraction"] * head_scale) ** 2
            ),
            "measurement_seed_components": [config["runtime"]["seed"], field, 4, 0, 0, 1],
            "observation_covariance_provenance": stats["provenance"],
            "realized_head_noise_sd_m": 0.0,
            "realized_pump_noise_sd_m3s": 0.0,
            "drift_end_to_end_m": 0.0,
        }
        header = {
            "field_id": field,
            "scene_id": config["physics"]["scene_id"],
            "dataset_type": "protocol_record",
            "protocol_id": "P3",
            "time_semantics": config["record_contract"]["time_semantics"],
            "observation_model": config["record_contract"]["observation_model"],
            "defect_version": config["record_contract"]["defect_version"],
            "time_grid_samples": config["time"]["selected_fastest_period_samples"],
            "design_id": config["physical_design_id"],
            "frequency_design_id": "FIXTURE",
            "implementation_only": True,
            "observation_locations_m": wells,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "record.npz"
            np.savez(
                path,
                **header,
                **{
                    f"{prefix}_{key}": value
                    for prefix in ("C0", "C1")
                    for key, value in measured.items()
                },
            )
            _, identity = visible_record(
                path, "C0", config, field_ids=[field], observation_statistics=stats
            )
            self.assertEqual(identity["condition"], "C0")
            with self.assertRaisesRegex(ValueError, "generation identity"):
                visible_record(path, "C1", config, field_ids=[field], observation_statistics=stats)
            np.savez(
                path,
                **{**header, "observation_model": "wrong-version"},
                **{f"C0_{key}": value for key, value in measured.items()},
            )
            with self.assertRaisesRegex(ValueError, "field/scene/protocol"):
                visible_record(path, "C0", config, field_ids=[field], observation_statistics=stats)
            np.savez(
                path,
                **header,
                **{
                    f"C0_{key}": value
                    for key, value in {**measured, "pump_mask": np.zeros_like(time, bool)}.items()
                },
            )
            with self.assertRaisesRegex(ValueError, "too few samples"):
                visible_record(path, "C0", config, field_ids=[field], observation_statistics=stats)

    def test_reject_wrong_checkpoint_and_frequency(self):
        fixture = self.fixture
        model = fixture.model()
        identity = {"support": fixture.support, "scene_id": self.config["physics"]["scene_id"]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for channel, name in enumerate(model.names):
                (root / name).mkdir()
                torch.save(
                    {
                        "run_identity": {
                            "identity": identity,
                            "channel": channel,
                            "task": "frequency",
                            "architecture": fixture.arch,
                            "physical_config": self.config["physics"],
                        },
                        "epoch": 0,
                        "updates": 0,
                        "best_metric": 1.0,
                        "normalization": fixture.norm[name],
                        "status": "SYNTHETIC",
                        "model": model.channels[name].state_dict(),
                    },
                    root / name / "best.pt",
                )
            original = checkpoint_description(root)
            path = root / "model.json"
            changed = {**original, "format": "incorrect"}
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not a three-channel"):
                load_three_channel_model(path, self.config, "cpu")
            path.write_text(json.dumps(original), encoding="utf-8")
            low = root / "low" / "best.pt"
            wrong = torch.load(low, weights_only=False)
            wrong["model"] = model.channels["mid"].state_dict()
            torch.save(wrong, low)
            with self.assertRaisesRegex(ValueError, "checkpoint contents"):
                load_three_channel_model(path, self.config, "cpu")
            legacy = {key: value for key, value in original.items() if key != "checkpoint_sha256"}
            path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256 declaration"):
                load_three_channel_model(path, self.config, "cpu")
        with self.assertRaisesRegex(ValueError, "outside registered local support"):
            model(torch.zeros((1, 1, 8, 8)), [0.1, 0.55, 0.83])

    def test_wrong_basis_is_rejected(self):
        parent = self.fixture.basis
        prefix = parent.truncated(2)
        spec = {"rank": 2, "parent_rank": parent.rank}
        validate_nested_inverse_basis(prefix, parent, spec)
        wrong = replace(prefix, vectors=-prefix.vectors)
        with self.assertRaisesRegex(ValueError, "exact frozen design prefix"):
            validate_nested_inverse_basis(wrong, parent, spec)
        with TemporaryDirectory() as directory:
            from pchno.common import file_sha256

            child_file = Path(directory) / "kl_basis.npz"
            parent_file = Path(directory) / "design_basis.npz"
            save_kl_basis(child_file, prefix)
            save_kl_basis(parent_file, parent)
            config = {
                **self.config,
                "kl": {
                    "inverse_rank": 2,
                    "design_rank": 3,
                    "inverse_basis_npz_sha256": file_sha256(child_file),
                    "design_basis_npz_sha256": file_sha256(parent_file),
                },
            }
            identifier = config["physical_design_id"]
            authority = {
                "physical_design_id": identifier,
                "rank": 2,
                "metadata": {
                    k: v
                    for k, v in json.loads(child_file.with_suffix(".json").read_text()).items()
                    if k != "eigenvalues"
                },
            }
            frozen = {
                "design_id": identifier,
                "kl": {"rank": 3, "basis": "design_basis.npz"},
                "inverse_parameterization": {
                    **spec,
                    "test_accessed": False,
                    "basis_authority": authority,
                    "schema_version": 1,
                    "kind": "KL_PREFIX_OF_FROZEN_DESIGN_V1",
                },
            }
            with self.assertRaisesRegex(FileNotFoundError, "parent KL basis is required"):
                load_formal_kl_basis(child_file, frozen, config)
            _, evidence = load_formal_kl_basis(
                child_file, frozen, config, frozen_path=Path(directory) / "frozen.json"
            )
            self.assertEqual(evidence["parent_prefix_verified"], "PASS")
            self.assertEqual(evidence["parent_sha256"], file_sha256(parent_file))
            save_kl_basis(parent_file, replace(parent, vectors=-parent.vectors))
            with self.assertRaisesRegex(ValueError, "not the frozen parent"):
                load_formal_kl_basis(child_file, frozen, config, parent_path=parent_file)
            config["kl"]["design_basis_npz_sha256"] = file_sha256(parent_file)
            with self.assertRaisesRegex(ValueError, "exact frozen design prefix"):
                load_formal_kl_basis(child_file, frozen, config, parent_path=parent_file)
            save_kl_basis(child_file, wrong)
            with self.assertRaisesRegex(ValueError, "not the frozen inverse"):
                load_formal_kl_basis(child_file, frozen, config)

    def test_configuration_and_formal_scope_reject_wrong_inputs(self):
        config = deepcopy(self.config)
        config["runtime"] = {"seed": 31}
        config["splits"]["dev"] = 3
        config["protocol"]["optimizer_development_count"] = 1
        config["physical_design_id"] = "EXTERNAL_FIXTURE"
        config["protocol"].update(
            design_identity_sha256=declaration_digest(config["physical_design_id"]),
            frequency_design_id="EXTERNAL_FIXTURE_FREQUENCY",
        )
        config["kl"] = {
            "inverse_rank": 2,
            "design_rank": 3,
            "inverse_basis_npz_sha256": "1" * 64,
            "design_basis_npz_sha256": "2" * 64,
        }
        changed = deepcopy(config)
        changed["physics"]["storage_coefficient"] *= 1.01
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            with self.assertRaises(FileNotFoundError):
                load_config(path)
            path.write_text(json.dumps(config), encoding="utf-8")
            digest = file_sha256(path)
            self.assertEqual(load_config(path, expected_sha256=digest), config)
            with self.assertRaisesRegex(ValueError, "missing trusted digest"):
                load_config(path)
            changed["physical_design_id"] = "DIFFERENT_FIXTURE"
            path.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                load_config(path, expected_sha256=digest)
            with self.assertRaisesRegex(ValueError, "physical design identity"):
                load_config(path, expected_sha256=file_sha256(path))
        start = config["splits"]["train_max"] + config["splits"]["val"]
        field_ids = list(range(start, start + config["splits"]["dev"]))
        scope = mainline_dev_scope(config, field_ids)
        frozen = {"formal_dev_scope": {"field_ids": field_ids}}
        record = {
            "field_id": scope["inverse_field_ids"][0],
            "design_id": config["physical_design_id"],
            "implementation_only": False,
            "frequency_design_id": "TEST_FREQUENCY",
        }
        validate_inverse_route(config, frozen, record, "C0", (0,))
        for condition, tones, identity, message in [
            ("C1", (0,), record, "tone subset"),
            ("C0", (0,), {**record, "field_id": start}, "outside the frozen inversion panel"),
            ("C0", (0,), {**record, "implementation_only": True}, "formal physical design"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_inverse_route(config, frozen, identity, condition, tones)
        with self.assertRaisesRegex(ValueError, "frequency design identities"):
            validate_inverse_route(config, frozen, record, "C0", (0,), "OTHER_FREQUENCY")
        with self.assertRaisesRegex(ValueError, "overlapping split identities"):
            validate_splits(
                self.config, {"field_ids": {"train": [1], "val": [2], "dev": [], "test": [1]}}
            )

    def test_map_checkpoint_interrupt_resume_and_budget(self):
        initial = torch.tensor([0.2, -0.4])

        def objective(alpha):
            return (alpha - 1).double().square().sum()

        options = {
            **self.config["inversion"],
            "adam_steps": 2,
            "lbfgs_steps": 2,
            "checkpoint_identity": {"record": "synthetic"},
        }
        direct = optimize_whitened(initial, objective, **options)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.pt"
            with self.assertRaises(KeyboardInterrupt):
                optimize_whitened(
                    initial, objective, checkpoint_path=path, interrupt_after=1, **options
                )
            wrong = {**options, "checkpoint_identity": {"record": "other"}}
            with self.assertRaisesRegex(ValueError, "resume identity"):
                optimize_whitened(initial, objective, checkpoint_path=path, resume=True, **wrong)
            restored = optimize_whitened(
                initial, objective, checkpoint_path=path, resume=True, **options
            )
            np.testing.assert_array_equal(
                restored["objective_history"], direct["objective_history"]
            )
            torch.testing.assert_close(restored["alpha"], direct["alpha"], atol=0, rtol=0)
        limited = optimize_whitened(initial, objective, max_evaluations=2, **options)
        self.assertEqual(limited["stopping_reason"], "EVALUATION_BUDGET")
        self.assertEqual(limited["function_evaluations"], 2)
        self.assertEqual(limited["next_adam"], 0)
        torch.testing.assert_close(limited["current_alpha"], initial, atol=0, rtol=0)
        converged = optimize_whitened(torch.zeros(2), lambda alpha: alpha.square().sum(), **options)
        self.assertEqual(converged["stopping_reason"], "CONVERGED")
        with self.assertRaisesRegex(ValueError, "finite nonempty floating"):
            optimize_whitened(torch.tensor([np.nan]), objective, **options)
        with self.assertRaisesRegex(ValueError, "NONFINITE_MAP_OBJECTIVE"):
            optimize_whitened(initial, lambda alpha: alpha.sum() * np.inf, **options)
        with self.assertRaisesRegex(ValueError, "invalid MAP budget"):
            optimize_whitened(initial, objective, max_evaluations=0, **options)

    def test_physical_grid_signed_source_reference_and_adjoint(self):
        from baselines.numerical_map import NumericalTransfer, numerical_map

        front = infer_fixed_reference(self.fixture.record, self.config)
        basis = self.fixture.basis
        field = basis.reconstruct([0.2, 0.0, -0.1])[0]
        omega = self.fixture.omega
        solver = NumericalTransfer(self.config)
        grid = solver.grid
        self.assertTrue(np.all(np.diff(grid.x_edges) > 0))
        self.assertTrue(np.all(grid.cell_areas > 0))
        self.assertEqual(grid.cell_areas[grid.roi_slice].shape, field.shape)
        geometry = deepcopy(self.config)
        networks = geometry["physics"]["observations"]["candidate_networks"]
        networks[next(iter(networks))]["wells_per_ring"] = 6
        sources, receivers = new_source_geometry(geometry)
        self.assertEqual((len(sources), len(receivers)), (2, 4))
        self.assertTrue(all(source not in receivers for source in sources))
        truth = simulate_p3_transfer(self.config, field, omega)
        system = regional_transfer_system(self.config, field)
        head = system.solve(float(omega[0]))
        np.testing.assert_allclose(
            (system.stiffness + 1j * omega[0] * system.mass) @ head.ravel(), system.rhs, atol=1e-13
        )
        np.testing.assert_array_equal(
            head[system.grid.roi_slice] / truth["source_coefficients"][0].real,
            truth["transfer_field"][0],
        )
        self.assertLess(float(truth["source_integrated_rate_m3s"]), 0)
        self.assertEqual(
            float(truth["source_integrated_rate_m3s"]),
            -self.config["physics"]["pumping"]["rate_m3s"],
        )
        self.assertEqual(truth["transfer_field"].shape, (3, 8, 8))
        target, lower, _ = front["fixed_reference"].subset(np.arange(3))
        value, grad, prediction = solver.data_value_gradient(field, omega, target, lower)
        np.testing.assert_allclose(prediction, truth["transfer_wells"].T, rtol=1e-13, atol=1e-12)
        tangent = basis.vectors[:, 0].reshape(field.shape)
        epsilon = 1e-5
        plus = solver.data_value_gradient(field + epsilon * tangent, omega, target, lower)[0]
        minus = solver.data_value_gradient(field - epsilon * tangent, omega, target, lower)[0]
        np.testing.assert_allclose(
            grad @ tangent.ravel(), (plus - minus) / (2 * epsilon), rtol=2e-6, atol=1e-8
        )
        self.assertGreater(value, 0)
        ref = reference_frequency_response(self.config, omega)
        scale = np.exp(epsilon)
        hi = reference_frequency_response(self.config, omega * scale)["transfer_wells"]
        lo = reference_frequency_response(self.config, omega / scale)["transfer_wells"]
        fd = (hi - lo) / (2 * epsilon)
        np.testing.assert_allclose(
            ref["log_frequency_jacobian"].sum(axis=1),
            np.stack((fd.real, fd.imag), axis=-1).ravel(),
            atol=1e-8,
        )
        result = numerical_map(front, basis, self.config)
        self.assertLess(result["best_objective"], result["objective_history"][0, 0])

    def test_three_channel_training_cli_from_external_label_files(self):
        config = self.config
        centers = self.fixture.command.tolist()
        protocol = {
            "frequency_design_id": "SYNTHETIC_FREQUENCY",
            "PROTOCOLS": {
                "P1-L": centers[:1],
                "P1-M": centers[1:2],
                "P1-H": centers[2:],
                "P3": centers,
            },
        }
        support = mainline_support(config, protocol)
        splits = {"field_ids": {"train": [1], "val": [2], "dev": [3], "test": [4]}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol_path, config_path, split_path = [
                root / name for name in ("domain.json", "config.json", "splits.json")
            ]
            for path, payload in (
                (protocol_path, protocol),
                (config_path, config),
                (split_path, splits),
            ):
                path.write_text(json.dumps(payload), encoding="utf-8")
            for split, field_id in [("train", 1), ("val", 2), ("dev", 3)]:
                folder = root / split
                folder.mkdir()
                omega = [
                    float(center * np.exp(d))
                    for center in centers
                    for d in support["train_delta" if split == "train" else "val_delta"]
                ]
                field = self.fixture.basis.reconstruct([0.3 * field_id, 0.2, -0.1])[0]
                physical = simulate_p3_transfer(config, field, omega)
                header = {
                    "scene_id": config["physics"]["scene_id"],
                    "dataset_type": "operator",
                    "design_id": config["physical_design_id"],
                    "frequency_design_id": protocol["frequency_design_id"],
                    "split": split,
                    "field_ids": [field_id],
                    "selected_network": "SYNTHETIC_RING",
                    "protocol_id": "P3",
                    "well_count": len(observation_wells(config)),
                    "omegas_rad_s": omega,
                    "physical_contract": label_physical_contract(config),
                    "implementation_only": True,
                }
                (folder / "dataset.json").write_text(json.dumps(header), encoding="utf-8")
                members = {
                    key: header[key]
                    for key in (
                        "scene_id",
                        "dataset_type",
                        "design_id",
                        "frequency_design_id",
                        "implementation_only",
                    )
                }
                physical.pop("scene_id")
                np.savez(
                    folder / f"case_{field_id:05d}.npz",
                    field_id=field_id,
                    lnT=field,
                    omegas=omega,
                    **members,
                    **physical,
                )
            for channel in ("low", "mid", "high"):
                argv = [
                    "train_fno",
                    "--config",
                    str(config_path),
                    "--train-data",
                    str(root / "train"),
                    "--val-data",
                    str(root / "val"),
                    "--splits",
                    str(split_path),
                    "--frequency-domain",
                    str(protocol_path),
                    "--output",
                    str(root / "channels"),
                    "--channel",
                    channel,
                    "--device",
                    "cpu",
                    "--bounded-smoke",
                    "--max-updates",
                    "1",
                    "--execute",
                ]
                with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                    training_mainline_cli()
                payload = torch.load(root / "channels" / channel / "latest.pt", weights_only=False)
                self.assertEqual(payload["updates"], 1)
                self.assertEqual(payload["epoch"], 1)
                self.assertEqual(len(payload["history"]), 1)
            with (
                patch("sys.argv", [*argv, "--resume"]),
                redirect_stdout(io.StringIO()),
            ):
                training_mainline_cli()
            resumed = torch.load(root / "channels" / "high" / "latest.pt", weights_only=False)
            self.assertEqual((resumed["updates"], resumed["epoch"]), (2, 2))
            model, descriptor = load_three_channel_model(
                root / "channels" / "bounded_model.json", config, "cpu"
            )
            self.assertEqual(set(descriptor["checkpoint_sha256"]), set(model.names))
            self.assertEqual(len(set(descriptor["checkpoint_sha256"].values())), 3)
            dev_argv = [
                "train_fno",
                "--config",
                str(config_path),
                "--dev-data",
                str(root / "dev"),
                "--splits",
                str(split_path),
                "--frequency-domain",
                str(protocol_path),
                "--output",
                str(root / "channels"),
                "--bounded-smoke",
                "--execute",
            ]
            prior = root / "channels" / "bounded_admitted_model.json"
            prior.write_text("{}", encoding="utf-8")
            with (
                patch("sys.argv", dev_argv),
                self.assertRaisesRegex(SystemExit, "DEV channels failed"),
            ):
                training_mainline_cli()
            evidence_path = root / "channels" / "bounded_dev_validation.json"
            evaluated = json.loads(evidence_path.read_text(encoding="utf-8"))
            self.assertEqual((evaluated["split"], evaluated["field_count"]), ("DEV", 1))
            self.assertTrue(any(row["status"] == "FAIL" for row in evaluated["channels"].values()))
            self.assertFalse((root / "channels" / "model.json").exists())
            self.assertFalse(prior.exists())

            formal = deepcopy(config)
            formal["runtime"] = {"seed": 31}
            dev_ids = canonical_splits(formal)["dev"]
            gate = dev_validation_contract(descriptor, formal, dev_ids)
            self.assertEqual(
                gate,
                dev_validation_contract(
                    json.loads(json.dumps(descriptor, sort_keys=True)), formal, dev_ids
                ),
            )
            manifest_labels = {
                "header_sha256": ["a" * 64],
                "labels": [
                    {"dataset": 0, "field_id": field_id, "sha256": "b" * 64} for field_id in dev_ids
                ],
            }
            gate.update(
                dataset_manifest=manifest_labels,
                dataset_manifest_sha256=declaration_digest(manifest_labels),
            )
            for name, item in gate["channels"].items():
                item.update(
                    status="FAIL" if name == "mid" else "PASS",
                    metrics={k: 0.0 for k in gate["thresholds"]},
                    rows=[
                        {
                            "field_id": field_id,
                            "omega_rad_s": omega,
                            "dataset": 0,
                            "full_field_relative_l2": 0.0,
                            "well_relative_l2": 0.0,
                        }
                        for field_id in dev_ids
                        for omega in item["omegas_rad_s"]
                    ],
                )
            receipt = root / "channels" / "dev_validation.json"
            receipt.write_text(json.dumps(gate), encoding="utf-8")
            manifest = root / "channels" / "model.json"
            manifest.write_text(
                json.dumps({**descriptor, "dev_validation_sha256": file_sha256(receipt)})
            )
            with self.assertRaisesRegex(ValueError, "mid DEV validation did not pass"):
                load_three_channel_model(manifest, formal, "cpu", formal=True)

            from pchno.data import FrequencyLabelDataset, MainlineLabels

            with self.assertRaisesRegex(ValueError, "do not open TEST"):
                MainlineLabels([root / "test"], config, protocol, "test", [4])
            labels = MainlineLabels([root / "dev"], config, protocol, "dev", [3])
            with self.assertRaisesRegex(ValueError, "requires TRAIN"):
                task_normalization(FrequencyLabelDataset(labels, support, 0), np.ones((8, 8), bool))
            with self.assertRaisesRegex(ValueError, "dataset identity"):
                MainlineLabels([root / "train"], config, protocol, "dev", [3])

    def test_resource_interrupt_rolls_back_map_and_releases_writer_lock(self):
        from pchno.resources import StopRequest, StopRequested, exclusive_output

        initial = torch.tensor([0.2, -0.3])
        options = {**self.config["inversion"], "checkpoint_identity": "synthetic-signal"}

        def objective(alpha):
            return (alpha - 1).square().sum()

        test_calls = 0
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "map.pt"
            with self.assertRaises(StopRequested), StopRequest() as stop, exclusive_output(root):

                def interrupt(alpha):
                    nonlocal test_calls
                    test_calls += 1
                    if test_calls == 2:
                        stop.request("synthetic cancellation")
                    return objective(alpha)

                optimize_whitened(
                    initial, interrupt, **options, checkpoint_path=checkpoint, stop_request=stop
                )
            self.assertFalse((root / ".writer.lock").exists())
            committed = torch.load(checkpoint, weights_only=True)
            self.assertEqual(committed["reason"], "INTERRUPTED")
            self.assertEqual(committed["steps"], (0, 0))
            torch.testing.assert_close(committed["alpha"], initial, atol=0, rtol=0)
            with exclusive_output(root):
                resumed = optimize_whitened(
                    initial, objective, **options, checkpoint_path=checkpoint, resume=True
                )
            direct = optimize_whitened(initial, objective, **options)
            torch.testing.assert_close(resumed["alpha"], direct["alpha"], atol=0, rtol=0)

    def test_failed_formal_dev_preflight_revokes_both_old_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = [root / "model.json", root / "dev_validation.json"]
            for artifact in artifacts:
                artifact.write_text("{}", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                training_mainline_cli(
                    [
                        "--config",
                        str(root / "missing.json"),
                        "--dev-data",
                        str(root / "dev"),
                        "--splits",
                        str(root / "splits.json"),
                        "--frequency-domain",
                        str(root / "domain.json"),
                        "--output",
                        str(root),
                        "--execute",
                    ]
                )
            self.assertTrue(all(not artifact.exists() for artifact in artifacts))
