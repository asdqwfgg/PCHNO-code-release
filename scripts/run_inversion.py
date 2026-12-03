"""Run three-tone joint MAP on one external PCHNO observation record."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from pchno.resources import StopRequest, bootstrap_threads, exclusive_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", help="trusted external formal configuration digest")
    parser.add_argument(
        "--bounded-smoke", action="store_true", help="implementation-only synthetic test"
    )
    for name in ("record", "frozen", "basis", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--tones", choices=("joint", "low", "mid", "high"), default="joint")
    parser.add_argument("--numerical-baseline", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--weights", type=Path, help="optional checkpoint root")
    parser.add_argument("--checkpoint", type=Path, help="committed MAP state")
    parser.add_argument(
        "--parent-basis", type=Path, required=True, help="frozen parent design KL artifact"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--numeric-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.numerical_baseline and (args.model or args.weights or args.tones != "joint"):
        parser.error("the numerical comparison uses the joint route and numerical forward model")
    if not args.numerical_baseline and not args.model:
        parser.error("--model is required for the FNO route")
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint and args.checkpoint.resolve() == args.output.resolve():
        parser.error("checkpoint and result must use different paths")
    bootstrap_threads()

    import numpy as np

    from pchno.protocol import (
        bind_design_identity,
        declaration_digest,
        load_config,
        validate_inverse_route,
    )
    from pchno.common import file_sha256
    from pchno.parameterization import load_formal_kl_basis
    from pchno.records import visible_record

    supplied = load_config(
        args.config, bounded=args.bounded_smoke, expected_sha256=args.config_sha256
    )
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    config = bind_design_identity(supplied, frozen["design_id"])
    if frozen["frequency_design_id"] != config["protocol"].get(
        "frequency_design_id", frozen["frequency_design_id"]
    ):
        raise ValueError(
            "frozen observation frequency design differs from the external configuration"
        )
    record_sha256 = file_sha256(args.record)
    field_ids = frozen["formal_dev_scope"]["field_ids"]
    record, identity = visible_record(
        args.record,
        args.condition,
        config,
        field_ids=field_ids,
        observation_statistics=frozen["observation_statistics"],
    )
    tones = {"joint": (0, 1, 2), "low": (0,), "mid": (1,), "high": (2,)}[args.tones]
    validate_inverse_route(
        config, frozen, identity, args.condition, tones, frozen["frequency_design_id"]
    )
    basis, basis_identity = load_formal_kl_basis(
        args.basis, frozen, config, frozen_path=args.frozen, parent_path=args.parent_basis
    )
    options = {
        "checkpoint_path": args.checkpoint,
        "resume": args.resume,
        "basis_identity": declaration_digest(basis_identity),
    }
    model_doc = None
    if args.numerical_baseline:
        if args.condition not in config["protocol"]["numerical_map_conditions"]:
            parser.error("condition is outside the numerical comparison protocol")
        from baselines.numerical_map import numerical_map
        from pchno.harmonics import infer_fixed_reference
        from pchno.physics import simulate_p3_transfer
    else:
        from pchno.models import load_three_channel_model
        from pchno.pipeline import invert_record

        model, model_doc = load_three_channel_model(
            args.model, config, args.device, formal=True, channel_root=args.weights
        )
        frequency_design = model_doc["identity"]["support"]["physical_frequency_design_id"]
        validate_inverse_route(config, frozen, identity, args.condition, tones, frequency_design)

    directories = {args.output.parent.resolve()}
    if args.checkpoint:
        directories.add(args.checkpoint.parent.resolve())
    with StopRequest() as stop, ExitStack() as locks:
        for directory in sorted(directories):
            locks.enter_context(exclusive_output(directory))
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            if args.checkpoint.exists() and not args.resume:
                raise FileExistsError(args.checkpoint)
        if args.numerical_baseline:
            front = infer_fixed_reference(record, config, stop_request=stop)
            result = numerical_map(front, basis, config, stop_request=stop, **options)
            result["physics"] = simulate_p3_transfer(
                config,
                result["estimated_Y"],
                front["pump_estimate"].omegas_rad_s,
                stop_request=stop,
            )
        else:
            front, result = invert_record(
                record,
                model,
                basis,
                config,
                tones=tones,
                physical_replay=True,
                model_identity=model_doc["checkpoint_sha256"],
                stop_request=stop,
                **options,
            )
        prediction = result["predicted_transfer"]
        if np.iscomplexobj(prediction):
            prediction = np.stack((prediction.real, prediction.imag), axis=-1)
        physical_field = result["physics"]["transfer_field"]
        physical_wells = result["physics"]["transfer_wells"]
        if not all(
            np.isfinite(value).all()
            for value in (result["estimated_Y"], prediction, physical_field, physical_wells)
        ):
            raise ValueError("nonfinite MAP estimate or physical replay")
        metadata = {
            "model_identity": model_doc["identity"] if model_doc else {"forward": "REGIONAL_FVM"},
            "checkpoint_sha256": model_doc["checkpoint_sha256"] if model_doc else {},
            "dev_validation_sha256": model_doc["dev_validation_sha256"] if model_doc else None,
            "basis_identity": basis_identity,
            "basis_sha256": basis_identity["sha256"],
            "record_identity": {**identity, "sha256": record_sha256},
            "config_identity": declaration_digest(config),
            "optimizer_configuration": config["inversion"],
            "convergence_status": result["stopping_reason"],
            "converged": result["converged"],
        }
        if file_sha256(args.record) != record_sha256:
            raise ValueError("observation record changed during inversion")
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        try:
            with temporary.open("wb") as output:
                np.savez_compressed(
                    output,
                    estimated_lnT=result["estimated_Y"],
                    alpha=result["alpha"].detach().cpu().numpy(),
                    objective_history=result["objective_history"],
                    objective_history_columns=result["objective_history_columns"],
                    objective_history_stages=result["objective_history_stages"],
                    omega_hat=front["pump_estimate"].omegas_rad_s,
                    observed_transfer=front["fixed_reference"].observation.pack(),
                    predicted_transfer=prediction,
                    R_star=front["fixed_reference"].residual_covariance,
                    physical_transfer=physical_field,
                    physical_wells=physical_wells,
                    stopping_reason=result["stopping_reason"],
                    metadata=json.dumps(metadata, sort_keys=True, allow_nan=False),
                    tones=np.asarray(tones),
                    backend="numerical" if args.numerical_baseline else "fno",
                )
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
