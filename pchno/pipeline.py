"""Connect measured records, frozen surrogate predictions, and joint MAP."""

import numpy as np

from .harmonics import infer_fixed_reference
from .inversion import joint_reference_map
from .physics import grid_from_config, observation_wells, simulate_p3_transfer
from .protocol import declaration_digest


def invert_record(
    record,
    model,
    basis,
    config,
    *,
    tones=(0, 1, 2),
    optimizer=None,
    physical_replay=False,
    checkpoint_path=None,
    resume=False,
    model_identity=None,
    basis_identity=None,
    stop_request=None,
):
    """Estimate one log-transmissivity field from the calibrated record."""
    grid = grid_from_config(config)
    wells = observation_wells(config)
    if len(record["h_obs_m"]) != len(wells):
        raise ValueError("head rows must follow the configured receiver order")
    locations = np.array([(well.x / grid.length_x, well.y / grid.length_y) for well in wells])
    front = infer_fixed_reference(record, config, stop_request=stop_request)
    if len(front["pump_estimate"].omegas_rad_s) != 3:
        raise ValueError("joint PCHNO requires three calibrated tones")
    result = joint_reference_map(
        model,
        basis,
        front,
        config,
        locations,
        tones=tones,
        optimizer=optimizer,
        checkpoint_path=checkpoint_path,
        resume=resume,
        model_identity=model_identity,
        basis_identity=basis_identity,
        observation_identity=declaration_digest(front["input_identity"]),
        stop_request=stop_request,
    )
    if physical_replay:
        result["physics"] = simulate_p3_transfer(
            config,
            result["estimated_Y"],
            front["pump_estimate"].omegas_rad_s,
            stop_request=stop_request,
        )
    return front, result
