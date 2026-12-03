"""Published numerical-model MAP comparison using the weighted FVM adjoint."""

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from pchno.harmonics import pack_transfer_coefficients
from pchno.inversion import optimize_whitened
from pchno.protocol import declaration_digest
from pchno.physics import (
    embed_roi_field,
    observation_wells,
    regional_grid_from_config,
    regional_scene_well,
    regional_source_vector,
    regional_transfer_system,
    simulate_p3_transfer,
    transmissivity_from_log_ratio,
)


class NumericalTransfer:
    """Geometry and weighted adjoint for the same regional FVM used in replay."""

    def __init__(self, config):
        self.config = config
        multiplier = config["physics"]["regional_domain"]["selected_boundary_delta_multiplier"]
        grid = self.grid = regional_grid_from_config(config, multiplier)
        wells = [regional_scene_well(grid, well) for well in observation_wells(config)]
        self.sample = csr_matrix(
            np.stack([-regional_source_vector(grid, well, 1.0) for well in wells])
        )
        ids = np.arange(grid.nx * grid.ny).reshape(grid.shape)
        self.p = np.concatenate((ids[:, :-1].ravel(), ids[:-1, :].ravel()))
        self.q = np.concatenate((ids[:, 1:].ravel(), ids[1:, :].ravel()))
        horizontal = (grid.ny, grid.nx - 1)
        vertical = (grid.ny - 1, grid.nx)
        dx = grid.cell_width_x
        dy = grid.cell_width_y
        self.area = np.concatenate(
            (
                np.broadcast_to(dy[:, None], horizontal).ravel(),
                np.broadcast_to(dx[None, :], vertical).ravel(),
            )
        )
        self.dp = np.concatenate(
            (
                np.broadcast_to(dx[None, :-1] / 2, horizontal).ravel(),
                np.broadcast_to(dy[:-1, None] / 2, vertical).ravel(),
            )
        )
        self.dq = np.concatenate(
            (
                np.broadcast_to(dx[None, 1:] / 2, horizontal).ravel(),
                np.broadcast_to(dy[1:, None] / 2, vertical).ravel(),
            )
        )
        self.roi_ids = ids[grid.roi_slice].ravel()

    def data_value_gradient(self, field, omega, target, lower, *, stop_request=None):
        if stop_request:
            stop_request.check()
        system = regional_transfer_system(self.config, field)
        embed = embed_roi_field(field, self.grid, self.config)
        transmissivity = transmissivity_from_log_ratio(embed, self.config).ravel()
        p, q = self.p, self.q
        conductance = self.area / (self.dp / transmissivity[p] + self.dq / transmissivity[q])
        dgp = conductance**2 / self.area * self.dp / transmissivity[p]
        dgq = conductance**2 / self.area * self.dq / transmissivity[q]
        rate = -self.config["physics"]["pumping"]["rate_m3s"]
        factors, solutions, values = [], [], []
        for w in omega:
            if stop_request:
                stop_request.check()
            lu = splu((system.stiffness.astype(complex) + 1j * float(w) * system.mass).tocsc())
            solution = lu.solve(system.rhs.astype(complex))
            values.append(np.asarray(self.sample @ solution) / rate)
            factors.append(lu)
            solutions.append(solution)
        response = np.asarray(values).T
        residual = pack_transfer_coefficients(response) - target
        white = solve_triangular(lower, residual, lower=True, check_finite=False)
        weights = solve_triangular(lower.T, white, lower=False, check_finite=False).reshape(
            *response.shape, 2
        )
        value = 0.5 * float(white @ white)
        gradient = np.zeros(len(transmissivity))
        for k, (lu, solution) in enumerate(zip(factors, solutions)):
            if stop_request:
                stop_request.check()
            rhs = self.sample.T @ (weights[:, k, 0] - 1j * weights[:, k, 1])
            # The harmonic system is complex symmetric, so the adjoint uses A.T.
            adjoint = lu.solve(np.asarray(rhs), trans="T")
            face = (-(adjoint[p] - adjoint[q]) * (solution[p] - solution[q]) / rate).real
            gradient += np.bincount(p, weights=face * dgp, minlength=len(transmissivity))
            gradient += np.bincount(q, weights=face * dgq, minlength=len(transmissivity))
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise ValueError("nonfinite weighted numerical adjoint")
        return value, gradient[self.roi_ids], response


def numerical_map(
    front,
    basis,
    config,
    *,
    optimizer=None,
    checkpoint_path=None,
    resume=False,
    basis_identity=None,
    stop_request=None,
):
    """Run the same fixed-covariance KL-MAP using numerical predictions."""
    transfer = NumericalTransfer(config)
    vectors = torch.tensor(basis.vectors, dtype=torch.float32)
    scales = torch.sqrt(torch.tensor(basis.eigenvalues, dtype=torch.float32))
    target, lower, _ = front["fixed_reference"].subset(np.arange(3))
    omega = front["pump_estimate"].omegas_rad_s.astype(np.float32).astype(float)

    def decode(alpha):
        return (basis.mean + vectors @ (scales * alpha)).reshape(basis.metadata["shape"])

    def objective(alpha):
        value, gy, _ = transfer.data_value_gradient(
            decode(alpha.detach()).numpy(), omega, target, lower, stop_request=stop_request
        )
        return value, scales * (vectors.T @ torch.tensor(gy, dtype=torch.float32))

    options = {**config["inversion"], **(optimizer or {})}
    result = optimize_whitened(
        torch.zeros(basis.rank, dtype=torch.float32),
        objective,
        **options,
        stop_request=stop_request,
        checkpoint_path=checkpoint_path,
        resume=resume,
        checkpoint_identity={
            "method": "D0_PHYSICS",
            "record": declaration_digest(front["input_identity"]),
            "basis": basis_identity,
        },
    )
    field = result["estimated_Y"] = decode(result["alpha"]).numpy()
    result["predicted_transfer"] = simulate_p3_transfer(
        config, field, omega, stop_request=stop_request
    )["transfer_wells"].T
    return result
