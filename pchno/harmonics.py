"""Prescribed-frequency harmonic regression; FFT is deliberately only QA."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


class FrontendScientificFailure(ValueError):
    """Expected visible-record failure; never an I/O or numerical-integrity error."""

    STAGES = {
        "NO_VALID_RECORD": "RECORD_VALIDATION",
        "FORCING_PARAMETERS_NOT_IDENTIFIABLE": "PUMP_CALIBRATION",
        "CALIBRATION_FAILED": "PUMP_CALIBRATION",
        "BOUNDARY_CALIBRATION": "PUMP_CALIBRATION",
        "ZERO_SOURCE_COEFFICIENT": "PUMP_CALIBRATION",
        "HEAD_HARMONICS_NOT_IDENTIFIABLE": "HEAD_GLS",
    }

    def __init__(self, code, stage):
        if code not in self.STAGES or self.STAGES[code] != stage:
            raise ValueError("invalid scientific failure code/stage")
        super().__init__(code)
        self.code = code
        self.stage = stage

    def __setattr__(self, name, value):
        if name in ("code", "stage") and hasattr(self, name):
            raise AttributeError("scientific failure identity is immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in ("code", "stage"):
            raise AttributeError("scientific failure identity is immutable")
        super().__delattr__(name)

    def __reduce__(self):
        return type(self), (self.code, self.stage)


def design_matrix(time_s: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    t = np.asarray(time_s, float).reshape(-1)
    w = np.asarray(omegas, float).reshape(-1)
    if not len(t) or not len(w) or np.any(w <= 0):
        raise ValueError("time and known positive omegas are required")
    phase = t[:, None] * w[None, :]
    centered = (t - t.mean()) / max(np.ptp(t), 1e-12)
    return np.column_stack((np.ones(len(t)), centered, np.cos(phase), np.sin(phase)))


def forcing_parameter_order(frequency_count: int) -> tuple[str, ...]:
    if frequency_count < 1:
        raise ValueError("forcing parameter order requires at least one tone")
    return tuple(
        label
        for tone in range(1, frequency_count + 1)
        for label in (f"Re Cq_{tone}", f"Im Cq_{tone}", f"log omega_{tone}")
    )


def head_coefficient_order(well_count: int, frequency_count: int) -> tuple[str, ...]:
    if well_count < 1 or frequency_count < 1:
        raise ValueError("head coefficient order requires wells and tones")
    return tuple(
        label
        for well in range(1, well_count + 1)
        for tone in range(1, frequency_count + 1)
        for label in (f"Re Ch_w{well}_k{tone}", f"Im Ch_w{well}_k{tone}")
    )


def _covariance_factor(covariance: np.ndarray, count: int, label: str) -> np.ndarray:
    value = np.asarray(covariance, float)
    if value.ndim == 0:
        value = np.full(count, float(value))
    if value.ndim == 1:
        if value.shape != (count,) or np.any(~np.isfinite(value)) or np.any(value <= 0):
            raise ValueError(f"{label} must have finite positive variances")
        return np.sqrt(value)
    if value.shape != (count, count) or np.any(~np.isfinite(value)):
        raise ValueError(f"{label} must be finite [{count},{count}]")
    diagonal = np.diag(value)
    if np.all(diagonal > 0) and np.count_nonzero(value) == count:
        return np.sqrt(diagonal.copy())
    if not np.allclose(value, value.T, rtol=1e-10, atol=1e-14):
        raise ValueError(f"{label} must be symmetric [{count},{count}]")
    try:
        return np.linalg.cholesky(value)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{label} must be positive definite") from error


def _solve_factor(factor: np.ndarray, values: np.ndarray) -> np.ndarray:
    current = np.asarray(factor, float)
    array = np.asarray(values, float)
    if current.ndim == 1:
        if array.ndim < 1 or array.shape[0] != len(current):
            raise ValueError("covariance factor/array shapes disagree")
        return array / current.reshape((len(current),) + (1,) * (array.ndim - 1))
    if current.ndim == 2:
        from scipy.linalg import solve_triangular

        return solve_triangular(current, array, lower=True, check_finite=True)
    raise ValueError("covariance factor must be diagonal scale or Cholesky matrix")


def _qr_solve(
    design: np.ndarray,
    response: np.ndarray,
    rank_error: str,
    *,
    rank_stage: str | None = None,
    covariance: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    matrix = np.asarray(design, float)
    values = np.asarray(response, float)
    if (
        matrix.ndim != 2
        or values.ndim not in (1, 2)
        or values.shape[0] != matrix.shape[0]
        or not np.isfinite(matrix).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("GLS design/response shapes or finite values disagree")
    rank = int(np.linalg.matrix_rank(matrix))
    if rank != matrix.shape[1]:
        if rank_stage is not None:
            raise FrontendScientificFailure(rank_error, rank_stage)
        raise ValueError(rank_error)
    q, r = np.linalg.qr(matrix, mode="reduced")
    coefficient = np.linalg.solve(r, q.T @ values)
    if not covariance:
        return coefficient, None
    r_inverse = np.linalg.solve(r, np.eye(r.shape[0]))
    covariance = r_inverse @ r_inverse.T
    return coefficient, 0.5 * (covariance + covariance.T)


def _profiled_whitened(
    values: np.ndarray,
    columns: np.ndarray,
    factor: np.ndarray,
    rank_error: str,
    *,
    rank_stage: str | None = None,
) -> np.ndarray:
    whitened = _solve_factor(factor, np.asarray(columns, float))
    response = _solve_factor(factor, np.asarray(values, float))
    coefficient, _ = _qr_solve(
        whitened, response, rank_error, rank_stage=rank_stage, covariance=False
    )
    return response - whitened @ coefficient


@dataclass(frozen=True)
class PumpHarmonicEstimate:
    omegas_rad_s: np.ndarray
    coefficients_m3s: np.ndarray
    coefficient_covariance: np.ndarray
    log_frequency_covariance: np.ndarray
    omega_covariance: np.ndarray
    forcing_covariance: np.ndarray | None = None
    forcing_parameter_order: tuple[str, ...] = ()
    qc: dict[str, object] | None = None


@dataclass(frozen=True)
class HeadHarmonicEstimate:
    coefficients_m: np.ndarray
    coefficient_covariance: np.ndarray
    Rh: np.ndarray
    coefficient_order: tuple[str, ...]
    log_frequency_jacobian: np.ndarray


@dataclass(frozen=True)
class TransferObservation:
    coefficients_m_per_m3s: np.ndarray
    covariance_real_imag: np.ndarray
    well_count: int
    frequency_count: int

    def pack(self) -> np.ndarray:
        return pack_transfer_coefficients(self.coefficients_m_per_m3s)


def calibrate_pump_harmonics(
    q_obs: np.ndarray,
    timestamps: np.ndarray,
    mask: np.ndarray,
    omega_cmd: np.ndarray,
    Sigma_q: np.ndarray,
    *,
    frequency_ratio: float,
) -> PumpHarmonicEstimate:
    """Measured-pump-only variable projection and genuine joint local forcing covariance."""
    from scipy.optimize import least_squares

    observed = np.asarray(q_obs, float).reshape(-1)
    time = np.asarray(timestamps, float).reshape(-1)
    present = np.asarray(mask, bool).reshape(-1)
    command = np.asarray(omega_cmd, float).reshape(-1)
    if (
        observed.shape != time.shape
        or present.shape != time.shape
        or len(command) < 1
        or np.any(command <= 0)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("pump calibration inputs are invalid")
    if (
        not np.isfinite(time).all()
        or not np.isfinite(command).all()
        or not np.isfinite(observed[present]).all()
    ):
        raise ValueError("nonfinite pump calibration inputs")
    covariance = np.asarray(Sigma_q, float)
    selected = np.flatnonzero(present)
    factor = _covariance_factor(
        observed_covariance(covariance, selected, len(time)), len(selected), "Sigma_q"
    )
    t = time[selected]
    y = observed[selected]
    if len(t) < 2 + 3 * len(command):
        raise FrontendScientificFailure("FORCING_PARAMETERS_NOT_IDENTIFIABLE", "PUMP_CALIBRATION")
    centered = (t - t.mean()) / max(np.ptp(t), np.finfo(float).eps)
    z = np.column_stack((np.ones(len(t)), centered))
    bound = float(np.log(frequency_ratio))

    def harmonic_columns(omega: np.ndarray) -> np.ndarray:
        phase = t[:, None] * omega[None, :]
        return np.column_stack(
            tuple(
                column
                for tone in range(len(omega))
                for column in (np.cos(phase[:, tone]), -np.sin(phase[:, tone]))
            )
        )

    def residual(delta: np.ndarray) -> np.ndarray:
        return _profiled_whitened(
            y,
            np.column_stack((z, harmonic_columns(command * np.exp(delta)))),
            factor,
            "FORCING_PARAMETERS_NOT_IDENTIFIABLE",
            rank_stage="PUMP_CALIBRATION",
        )

    solved = least_squares(residual, np.zeros(len(command)), bounds=(-bound, bound), method="trf")
    omega_hat = command * np.exp(solved.x)
    columns = harmonic_columns(omega_hat)
    whitened = _solve_factor(factor, np.column_stack((z, columns)))
    beta, coefficient_covariance = _qr_solve(
        whitened,
        _solve_factor(factor, y),
        "FORCING_PARAMETERS_NOT_IDENTIFIABLE",
        rank_stage="PUMP_CALIBRATION",
    )
    complex_coefficient = beta[2::2] + 1j * beta[3::2]
    phase = t[:, None] * omega_hat[None, :]
    joint = np.empty((len(t), 3 * len(omega_hat)))
    for tone, (omega, value) in enumerate(zip(omega_hat, complex_coefficient)):
        joint[:, 3 * tone] = np.cos(phase[:, tone])
        joint[:, 3 * tone + 1] = -np.sin(phase[:, tone])
        joint[:, 3 * tone + 2] = (
            omega * t * (-value.real * np.sin(phase[:, tone]) - value.imag * np.cos(phase[:, tone]))
        )
    wz = _solve_factor(factor, z)
    qz, _ = np.linalg.qr(wz, mode="reduced")
    jacobian = _solve_factor(factor, joint)
    jacobian -= qz @ (qz.T @ jacobian)
    _, forcing_covariance = _qr_solve(
        jacobian,
        np.zeros(len(t)),
        "FORCING_PARAMETERS_NOT_IDENTIFIABLE",
        rank_stage="PUMP_CALIBRATION",
    )
    if (
        np.any(~np.isfinite(forcing_covariance))
        or not np.allclose(forcing_covariance, forcing_covariance.T, rtol=1e-10, atol=1e-14)
        or np.linalg.eigvalsh(forcing_covariance).min() <= 0
    ):
        raise ValueError("LOCAL_LINEARIZED_FORCING_COVARIANCE_INVALID")
    log_indices = np.arange(2, 3 * len(command), 3)
    log_covariance = forcing_covariance[np.ix_(log_indices, log_indices)]
    omega_covariance = np.diag(omega_hat) @ log_covariance @ np.diag(omega_hat)
    order = forcing_parameter_order(len(command))
    qc = {
        "status": "PASS" if solved.success else "CALIBRATION_FAILED",
        "active_mask": solved.active_mask.tolist(),
        "solver_success": bool(solved.success),
    }
    return PumpHarmonicEstimate(
        omega_hat,
        complex_coefficient,
        coefficient_covariance,
        log_covariance,
        omega_covariance,
        forcing_covariance,
        order,
        qc,
    )


def observed_covariance(covariance: np.ndarray, indices: np.ndarray, total: int) -> np.ndarray:
    """Select observed variances or the true dense covariance principal submatrix."""
    value = np.asarray(covariance, float)
    if value.ndim == 0:
        return np.full(len(indices), float(value))
    if value.shape == (total,):
        return value[indices]
    if value.shape == (total, total):
        return value[np.ix_(indices, indices)]
    raise ValueError("time covariance must be scalar, [T] variances, or [T,T]")


def infer_head_harmonics(
    h_obs: np.ndarray,
    timestamps: np.ndarray,
    mask: np.ndarray,
    omega_hat: np.ndarray,
    Sigma_h: np.ndarray,
) -> HeadHarmonicEstimate:
    """Joint GLS and exact log-frequency derivative, grouping identical well designs."""
    from scipy.linalg import solve_triangular, block_diag

    heads = np.asarray(h_obs, float)
    time = np.asarray(timestamps, float).reshape(-1)
    present = np.asarray(mask, bool)
    omega = np.asarray(omega_hat, float).reshape(-1)
    noise = np.asarray(Sigma_h, float)
    if (
        heads.ndim != 2
        or heads.shape[1] != len(time)
        or present.shape != heads.shape
        or not len(omega)
        or np.any(omega <= 0)
        or not np.isfinite(time).all()
        or not np.isfinite(omega).all()
    ):
        raise ValueError("head harmonic inputs are invalid")
    if not np.isfinite(heads[present]).all():
        raise ValueError("nonfinite observed head values")
    well_count, count = heads.shape[0], len(omega)
    shared = noise.ndim <= 1 or noise.shape == (len(time), len(time))
    if not shared and noise.shape not in {
        (well_count, len(time)),
        (well_count, len(time), len(time)),
    }:
        raise ValueError("Sigma_h shape is invalid")
    groups = {}
    for well in range(well_count):
        indices = np.flatnonzero(present[well])
        cov = observed_covariance(noise if shared else noise[well], indices, len(time))
        if len(indices) < 2 + 2 * count:
            raise FrontendScientificFailure("HEAD_HARMONICS_NOT_IDENTIFIABLE", "HEAD_GLS")
        key = (indices.tobytes(), cov.shape, cov.tobytes())
        groups.setdefault(key, []).append(well)
    coefficients = np.empty((well_count, count), complex)
    covariances = [None] * well_count
    blocks = [None] * well_count
    derivative = np.empty((well_count, 2 * count, count))
    # ponytail: groups live for one record only, bounded by its well count; no global QR cache.
    for wells in groups.values():
        indices = np.flatnonzero(present[wells[0]])
        t = time[indices]
        cov = observed_covariance(noise if shared else noise[wells[0]], indices, len(time))
        factor = _covariance_factor(cov, len(indices), "Sigma_h")
        design = design_matrix(t, omega)
        white = _solve_factor(factor, design)
        values = _solve_factor(factor, heads[np.ix_(wells, indices)].T)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite whitened head values")
        if not np.isfinite(white).all():
            raise ValueError("nonfinite whitened head design")
        if np.linalg.matrix_rank(white) != white.shape[1]:
            raise FrontendScientificFailure("HEAD_HARMONICS_NOT_IDENTIFIABLE", "HEAD_GLS")
        q, tri = np.linalg.qr(white, mode="reduced")
        beta = solve_triangular(tri, q.T @ values)
        error = values - white @ beta
        inverse = solve_triangular(tri, np.eye(tri.shape[0]))
        covariance = inverse @ inverse.T
        block = _coefficient_real_imag_covariance(covariance, count)
        for local, well in enumerate(wells):
            coefficients[well] = beta[2 : 2 + count, local] - 1j * beta[2 + count :, local]
            covariances[well] = covariance
            blocks[well] = block
        for tone, w in enumerate(omega):
            dd = np.zeros_like(design)
            dd[:, 2 + tone] = -w * t * np.sin(w * t)
            dd[:, 2 + count + tone] = w * t * np.cos(w * t)
            dw = _solve_factor(factor, dd)
            right = dw.T @ error - white.T @ (dw @ beta)
            db = solve_triangular(tri, solve_triangular(tri.T, right, lower=True))
            packed = np.stack((db[2 : 2 + count], -db[2 + count :]), axis=1).reshape(
                2 * count, len(wells)
            )
            derivative[wells, :, tone] = packed.T
    rh = block_diag(*blocks)
    np.linalg.cholesky(rh)
    order = head_coefficient_order(well_count, count)
    return HeadHarmonicEstimate(
        coefficients,
        np.asarray(covariances),
        rh,
        order,
        derivative.reshape(2 * well_count * count, count),
    )


def _coefficient_real_imag_covariance(covariance: np.ndarray, frequency_count: int) -> np.ndarray:
    nuisance = np.asarray(covariance).shape[-1] - 2 * frequency_count
    if nuisance < 1:
        raise ValueError("harmonic coefficient covariance has no nuisance columns")
    transform = np.zeros((2 * frequency_count, nuisance + 2 * frequency_count))
    for index in range(frequency_count):
        transform[2 * index, nuisance + index] = 1.0
        transform[2 * index + 1, nuisance + frequency_count + index] = -1.0
    return transform @ np.asarray(covariance, float) @ transform.T


def pack_transfer_coefficients(coefficients: np.ndarray) -> np.ndarray:
    """Global [well, tone, Re/Im] coordinate order used by every covariance path."""
    values = np.asarray(coefficients, complex)
    if values.ndim != 2:
        raise ValueError("transfer coefficients must be [well,tone]")
    return np.stack((values.real, values.imag), axis=-1).reshape(-1)


def transfer_coordinate_indices(
    well_count: int, frequency_count: int, tones: np.ndarray
) -> np.ndarray:
    selected = np.asarray(tones)
    if (
        selected.ndim != 1
        or not len(selected)
        or selected.dtype.kind not in "iu"
        or len(np.unique(selected)) != len(selected)
        or np.any(selected < 0)
        or np.any(selected >= frequency_count)
    ):
        raise ValueError("invalid frequency subset")
    return np.asarray(
        [
            2 * (well * frequency_count + int(tone)) + component
            for well in range(well_count)
            for tone in selected
            for component in (0, 1)
        ]
    )


@dataclass(frozen=True)
class FixedReferenceObservation:
    """Distinct observed-transfer and fixed residual covariance; neither changes with alpha."""

    observation: TransferObservation
    residual_covariance: np.ndarray
    residual_cholesky: np.ndarray
    reference: dict[str, object]
    coordinate_order: tuple[str, ...]

    def subset(self, tones: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = transfer_coordinate_indices(
            self.observation.well_count, self.observation.frequency_count, tones
        )
        if np.array_equal(indices, np.arange(len(self.residual_cholesky))):
            return self.observation.pack(), self.residual_cholesky, indices
        covariance = self.residual_covariance[np.ix_(indices, indices)]
        return self.observation.pack()[indices], np.linalg.cholesky(covariance), indices


def fixed_reference_observation(
    pump: PumpHarmonicEstimate,
    head: HeadHarmonicEstimate,
    physical_log_derivative: np.ndarray,
    reference: dict[str, object],
) -> FixedReferenceObservation:
    """First-order joint propagation in [Re Cq,Im Cq,log omega] coordinates."""
    source = np.asarray(pump.coefficients_m3s, complex)
    values = np.asarray(head.coefficients_m, complex)
    if (
        values.ndim != 2
        or source.shape != (values.shape[1],)
        or not np.isfinite(source).all()
        or np.any(np.abs(source) == 0)
        or not np.isfinite(values).all()
    ):
        raise ValueError("ZERO_SOURCE_OR_INVALID_COEFFICIENTS")
    if pump.qc is None or pump.qc.get("status") != "PASS":
        raise ValueError("CALIBRATION_FAILED")
    if any(pump.qc.get("active_mask", ())):
        raise ValueError("BOUNDARY_CALIBRATION")
    wells, count = values.shape
    size = 2 * wells * count
    cf = np.asarray(pump.forcing_covariance, float)
    rh = np.asarray(head.Rh, float)
    dh = np.asarray(head.log_frequency_jacobian, float)
    dp = np.asarray(physical_log_derivative, float)
    if (
        cf.shape != (3 * count, 3 * count)
        or rh.shape != (size, size)
        or dh.shape != (size, count)
        or dp.shape != (size, count)
        or tuple(pump.forcing_parameter_order) != forcing_parameter_order(count)
        or tuple(head.coefficient_order) != head_coefficient_order(wells, count)
    ):
        raise ValueError("COVARIANCE_COORDINATE_MISMATCH")
    for value in (cf, rh):
        if not np.isfinite(value).all() or not np.allclose(value, value.T, rtol=1e-12, atol=1e-14):
            raise ValueError("COVARIANCE_INVALID")
        np.linalg.cholesky(value)
    if not np.isfinite(dh).all() or not np.isfinite(dp).all():
        raise ValueError("FREQUENCY_DERIVATIVE_INVALID")
    jh = np.zeros((size, size))
    jf = np.zeros((size, 3 * count))

    def multiply(a):
        return np.array([[a.real, -a.imag], [a.imag, a.real]])

    for well in range(wells):
        for tone in range(count):
            row = 2 * (well * count + tone)
            jh[row : row + 2, row : row + 2] = multiply(1 / source[tone])
            jf[row : row + 2, 3 * tone : 3 * tone + 2] = multiply(
                -values[well, tone] / source[tone] ** 2
            )
    jf[:, 2::3] = jh @ dh
    residual_jac = jf.copy()
    residual_jac[:, 2::3] -= dp
    conditional = jh @ rh @ jh.T
    observed = conditional + jf @ cf @ jf.T
    residual = conditional + residual_jac @ cf @ residual_jac.T
    observed = (observed + observed.T) * 0.5
    residual = (residual + residual.T) * 0.5
    if not np.isfinite(observed).all() or not np.isfinite(residual).all():
        raise ValueError("COVARIANCE_INVALID")
    np.linalg.cholesky(observed)
    factor = np.linalg.cholesky(residual)
    for array in (observed, residual, factor, jf, residual_jac):
        array.setflags(write=False)
    observation = TransferObservation(values / source, observed, wells, count)
    return FixedReferenceObservation(
        observation,
        residual,
        factor,
        dict(reference),
        tuple(name.replace("Ch", "G") for name in head_coefficient_order(wells, count)),
    )


def frontend_identity(record, config):
    import json
    from .records import normalized_visible_record

    return json.loads(
        json.dumps(
            {
                "algorithm": "JOINT_GLS_ANALYTIC_FIXED_PHYSICAL_REFERENCE_V1",
                "record": {
                    key: value.tolist() for key, value in normalized_visible_record(record).items()
                },
                "physics": config["physics"],
                "frequency_design": config["frequency_design"],
            },
            allow_nan=False,
        )
    )


def infer_fixed_reference(record: dict, config: dict, *, stop_request=None) -> dict:
    """Visible-record boundary for the new method; truth cannot enter this interface."""
    from .physics import reference_frequency_response

    if stop_request:
        stop_request.check()
    forbidden = {
        "lnT",
        "Y_true",
        "q_exe_m3s",
        "h_phys_m",
        "omega_executed_rad_s",
        "source_coefficients_m3s",
        "transfer_field_m_per_m3s",
    }
    if forbidden & set(record):
        raise ValueError("HIDDEN_TRUTH_IN_OBSERVATION_INTERFACE")
    time = np.asarray(record["timestamps_s"], float)
    command = np.asarray(record["omega_command_rad_s"], float)
    if (
        command.shape != (3,)
        or not np.isfinite(command).all()
        or np.any(command <= 0)
        or np.any(np.diff(command) <= 0)
    ):
        raise ValueError("PCHNO records require three ordered positive command frequencies")
    if any(not np.isin(record[key], [False, True]).all() for key in ("pump_mask", "head_mask")):
        raise ValueError("invalid visible observation mask")
    heads = np.asarray(record["h_obs_m"])
    pump_values = np.asarray(record["q_obs_m3s"])
    if (
        time.ndim != 1
        or pump_values.shape != time.shape
        or heads.ndim != 2
        or heads.shape[1] != len(time)
        or np.asarray(record["pump_mask"]).shape != time.shape
        or np.asarray(record["head_mask"]).shape != heads.shape
    ):
        raise ValueError("invalid frontend record shapes")
    if (
        not np.asarray(record["pump_mask"], bool).any()
        or not np.asarray(record["head_mask"], bool).any(axis=1).all()
    ):
        raise FrontendScientificFailure("NO_VALID_RECORD", "RECORD_VALIDATION")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("invalid visible timestamps")
    pump = calibrate_pump_harmonics(
        pump_values,
        time,
        record["pump_mask"],
        command,
        record["Sigma_q"],
        frequency_ratio=config["local_support"]["frequency_ratio"],
    )
    if stop_request:
        stop_request.check()
    head = infer_head_harmonics(
        heads, time, record["head_mask"], pump.omegas_rad_s, record["Sigma_h"]
    )
    if stop_request:
        stop_request.check()
    active = np.asarray(pump.qc["active_mask"])
    if active.shape != np.asarray(pump.coefficients_m3s).shape:
        raise ValueError("invalid pump status shape")
    valid = np.isfinite(pump.coefficients_m3s) & (np.abs(pump.coefficients_m3s) > 0) & (active == 0)
    if not np.isfinite(pump.coefficients_m3s).all():
        raise ValueError("nonfinite source coefficient")
    if not pump.qc["solver_success"]:
        raise FrontendScientificFailure("CALIBRATION_FAILED", "PUMP_CALIBRATION")
    if np.any(active):
        raise FrontendScientificFailure("BOUNDARY_CALIBRATION", "PUMP_CALIBRATION")
    if np.any(np.abs(pump.coefficients_m3s) == 0):
        raise FrontendScientificFailure("ZERO_SOURCE_COEFFICIENT", "PUMP_CALIBRATION")
    physical = reference_frequency_response(config, pump.omegas_rad_s, stop_request=stop_request)
    # Keep persisted and in-process provenance structurally identical.
    physical["reference"]["well_coordinates_m"] = [
        list(pair) for pair in physical["reference"]["well_coordinates_m"]
    ]
    fixed = fixed_reference_observation(
        pump, head, physical["log_frequency_jacobian"], physical["reference"]
    )
    return {
        "pump_estimate": pump,
        "head_estimate": head,
        "fixed_reference": fixed,
        "accepted_tone_mask": valid,
        "status": "VALID_INTERIOR",
        "physical_reference": physical,
        "input_identity": frontend_identity(record, config),
    }
