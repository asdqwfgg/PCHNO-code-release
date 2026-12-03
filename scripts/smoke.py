"""Train, qualify, and invert a small implementation-only synthetic case."""

import argparse
import json
from pathlib import Path

from pchno.resources import bootstrap_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for synthetic artifacts"
    )
    args = parser.parse_args()
    bootstrap_threads()
    evidence = run(args.output)
    print(json.dumps(evidence, sort_keys=True))


def run(root):
    """Execute the same CPU training, DEV admission and MAP entry points."""
    import numpy as np
    import torch

    from pchno.common import atomic_write_json, file_sha256
    from pchno.data import commanded_pumping, endpoint_excluded_time_grid, label_physical_contract
    from pchno.parameterization import build_kl_basis, save_kl_basis
    from pchno.physics import observation_wells, simulate_p3_transfer, synthesize_head_series
    from pchno.protocol import canonical_splits, load_config, mainline_support, ordered_frequencies
    from pchno.training import training_mainline_cli
    from scripts.run_inversion import main as invert

    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    from pchno.protocol import synthetic_config_path

    config = load_config(synthetic_config_path(), bounded=True)
    config["training"].update(
        epochs=420,
        learning_rate=0.005,
        early_stopping_patience=130,
        scheduler_patience=26,
        source_mask_radius_cells=None,
    )
    config["model"]["fno"].update(width=16, projection_width=24, depth=2)
    config["physics"]["pumping"].update(x=4.5, y=4.5)
    config["protocol"]["frequency_design_id"] = "SYNTHETIC_FREQUENCY"
    design_id = config["physical_design_id"]
    centers = ordered_frequencies(config)
    domain = {
        "frequency_design_id": config["protocol"]["frequency_design_id"],
        "PROTOCOLS": {
            "P3": centers,
            **{name: [center] for name, center in zip(("P1-L", "P1-M", "P1-H"), centers)},
        },
    }
    splits = canonical_splits(config)
    support = mainline_support(config, domain)
    parent = build_kl_basis(config, 3)
    child = parent.truncated(2)
    parent_path, child_path = root / "design_basis.npz", root / "basis.npz"
    save_kl_basis(parent_path, parent)
    save_kl_basis(child_path, child)
    config["kl"].update(
        design_rank=parent.rank,
        inverse_rank=child.rank,
        design_basis_npz_sha256=file_sha256(parent_path),
        inverse_basis_npz_sha256=file_sha256(child_path),
    )
    config_path, splits_path, domain_path = (
        root / p for p in ("config.json", "splits.json", "domain.json")
    )
    atomic_write_json(config_path, config)
    atomic_write_json(
        splits_path, {"field_ids": splits, "seed_namespace": config["splits"]["seed_namespace"]}
    )
    atomic_write_json(domain_path, domain)
    provenance = {
        "scene_id": config["physics"]["scene_id"],
        "design_id": design_id,
        "frequency_design_id": domain["frequency_design_id"],
        "implementation_only": True,
    }
    wells = observation_wells(config)
    for split in ("train", "val", "dev"):
        folder = root / split
        folder.mkdir()
        delta = support["train_delta" if split == "train" else "val_delta"]
        nodes = [float(center * np.exp(step)) for center in centers for step in delta]
        dataset_type = {"dataset_type": "operator"}
        atomic_write_json(
            folder / "dataset.json",
            {
                **provenance,
                **dataset_type,
                "split": split,
                "field_ids": splits[split],
                "selected_network": config["physics"]["observations"]["selected_network"],
                "protocol_id": "P3",
                "well_count": len(wells),
                "omegas_rad_s": nodes,
                "physical_contract": label_physical_contract(config),
            },
        )
        for field_id in splits[split]:
            field = parent.reconstruct([0.18 + 0.00002 * field_id, 0.21, -0.05])[0]
            physical = simulate_p3_transfer(config, field, nodes)
            physical.pop("scene_id")
            np.savez_compressed(
                folder / f"case_{field_id:05d}.npz",
                **provenance,
                **dataset_type,
                field_id=field_id,
                lnT=field,
                omegas=nodes,
                **physical,
            )
    model_root = root / "model"
    common = [
        "--config",
        str(config_path),
        "--splits",
        str(splits_path),
        "--frequency-domain",
        str(domain_path),
        "--output",
        str(model_root),
        "--bounded-smoke",
        "--execute",
    ]
    for name in ("low", "mid", "high"):
        training_mainline_cli(
            [
                *common,
                "--train-data",
                str(root / "train"),
                "--val-data",
                str(root / "val"),
                "--channel",
                name,
            ]
        )
    training_mainline_cli([*common, "--dev-data", str(root / "dev")])

    record_path, frozen_path, result_path = (
        root / p for p in ("record.npz", "frozen.json", "result.npz")
    )
    field_id = splits["dev"][0]
    window = config["time"]
    time = endpoint_excluded_time_grid(
        centers, window["selected_analysis_cycles"], window["selected_fastest_period_samples"]
    )
    rate = config["physics"]["pumping"]["rate_m3s"]
    pump = commanded_pumping(time, centers, rate)
    transfer = simulate_p3_transfer(config, child.reconstruct([0.07, -0.03])[0], centers)
    heads = synthesize_head_series(
        np.full(3, -rate / 3), transfer["transfer_wells"].T, centers, time
    )
    head_scale = 0.2
    stats = {
        "h_ref_m": head_scale,
        "split": "train",
        "test_accessed": False,
        "provenance": "synthetic",
    }
    protocol = config["protocol"]
    record = {
        "timestamps_s": time,
        "q_obs_m3s": pump,
        "q_cmd_m3s": pump,
        "h_obs_m": heads,
        "omega_command_rad_s": centers,
        "pump_mask": np.ones_like(pump, bool),
        "head_mask": np.ones_like(heads, bool),
        "head_reference_m": head_scale,
        "dt_nominal_s": time[1],
        "Sigma_q": np.full(len(time), (rate * protocol["declared_pump_noise_fraction"]) ** 2),
        "Sigma_h": np.full(len(time), (head_scale * protocol["declared_head_noise_fraction"]) ** 2),
        "measurement_seed_components": [
            config["runtime"]["seed"],
            field_id,
            config["record_contract"]["p3_seed_index"],
            0,
            0,
            1,
        ],
        "observation_covariance_provenance": stats["provenance"],
        "realized_head_noise_sd_m": 0.0,
        "realized_pump_noise_sd_m3s": 0.0,
        "drift_end_to_end_m": 0.0,
    }
    contract = config["record_contract"]
    np.savez_compressed(
        record_path,
        **provenance,
        field_id=field_id,
        dataset_type="protocol_record",
        protocol_id="P3",
        defect_version=contract["defect_version"],
        observation_model=contract["observation_model"],
        time_semantics=contract["time_semantics"],
        observation_locations_m=transfer["observation_locations_m"],
        time_grid_samples=window["selected_fastest_period_samples"],
        **{f"C0_{key}": value for key, value in record.items()},
    )
    child_metadata = json.loads(child_path.with_suffix(".json").read_text(encoding="utf-8"))
    atomic_write_json(
        frozen_path,
        {
            "design_id": design_id,
            "frequency_design_id": domain["frequency_design_id"],
            "formal_dev_scope": {"field_ids": splits["dev"]},
            "observation_statistics": stats,
            "kl": {"rank": parent.rank, "basis": parent_path.name},
            "inverse_parameterization": {
                "schema_version": 1,
                "kind": "KL_PREFIX_OF_FROZEN_DESIGN_V1",
                "test_accessed": False,
                "rank": child.rank,
                "parent_rank": parent.rank,
                "basis_authority": {
                    "physical_design_id": design_id,
                    "rank": child.rank,
                    "metadata": {
                        key: value for key, value in child_metadata.items() if key != "eigenvalues"
                    },
                },
            },
        },
    )
    descriptor = model_root / "bounded_admitted_model.json"
    invert(
        [
            "--config",
            str(config_path),
            "--bounded-smoke",
            "--record",
            str(record_path),
            "--condition",
            "C0",
            "--frozen",
            str(frozen_path),
            "--basis",
            str(child_path),
            "--parent-basis",
            str(parent_path),
            "--model",
            str(descriptor),
            "--output",
            str(result_path),
        ]
    )
    with np.load(result_path, allow_pickle=False) as result:
        evidence = json.loads(result["metadata"].item())
        replay = simulate_p3_transfer(config, result["estimated_lnT"], result["omega_hat"])
        np.testing.assert_array_equal(result["physical_transfer"], replay["transfer_field"])
        np.testing.assert_array_equal(result["physical_wells"], replay["transfer_wells"])
        np.testing.assert_allclose(result["omega_hat"], centers, rtol=0, atol=1e-12)
        np.linalg.cholesky(result["R_star"])
        assert result["alpha"].shape == (child.rank,)
    model_doc = json.loads(descriptor.read_text(encoding="utf-8"))
    assert evidence["checkpoint_sha256"] == model_doc["checkpoint_sha256"]
    assert len(set(evidence["checkpoint_sha256"].values())) == 3
    assert evidence["dev_validation_sha256"] == file_sha256(
        model_root / "bounded_dev_validation.json"
    )
    assert evidence["record_identity"]["sha256"] == file_sha256(record_path)
    assert evidence["basis_sha256"] == file_sha256(child_path)
    assert evidence["basis_identity"]["parent_sha256"] == file_sha256(parent_path)
    assert evidence["basis_identity"]["parent_prefix_verified"] == "PASS"
    assert not (root / "test").exists()
    return {
        "implementation_only": True,
        "dev_channels": sorted(model_doc["checkpoint_sha256"]),
        "parent_prefix_verified": "PASS",
        "map_status": evidence["convergence_status"],
    }


if __name__ == "__main__":
    main()
