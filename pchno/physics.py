"""Finite-domain controlled P3 groundwater physics; no passive or tidal forcing."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class StructuredGrid:
    length_x: float
    length_y: float
    nx: int
    ny: int

    @property
    def dx(self) -> float:
        return self.length_x / self.nx

    @property
    def dy(self) -> float:
        return self.length_y / self.ny

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(
            (np.arange(self.nx) + 0.5) * self.dx, (np.arange(self.ny) + 0.5) * self.dy
        )

    def nearest_cell(self, x: float, y: float) -> tuple[int, int]:
        return int(np.clip(round(y / self.dy - 0.5), 0, self.ny - 1)), int(
            np.clip(round(x / self.dx - 0.5), 0, self.nx - 1)
        )


@dataclass(frozen=True)
class RegionalGrid:
    """Symmetric cell-centred mesh with an unchanged 2.5 m central ROI."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    roi_slice: tuple[slice, slice]
    variant: str = "base"
    r_max_m: float | None = None
    delta_max_m: float | None = None
    boundary_multiplier: int | None = None
    boundary_clearance_m: float | None = None

    @property
    def nx(self) -> int:
        return len(self.x_edges) - 1

    @property
    def ny(self) -> int:
        return len(self.y_edges) - 1

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def x_centers(self) -> np.ndarray:
        return 0.5 * (self.x_edges[:-1] + self.x_edges[1:])

    @property
    def y_centers(self) -> np.ndarray:
        return 0.5 * (self.y_edges[:-1] + self.y_edges[1:])

    @property
    def cell_width_x(self) -> np.ndarray:
        return np.diff(self.x_edges)

    @property
    def cell_width_y(self) -> np.ndarray:
        return np.diff(self.y_edges)

    @property
    def cell_areas(self) -> np.ndarray:
        return self.cell_width_y[:, None] * self.cell_width_x[None, :]

    @property
    def length_x(self) -> float:
        return float(self.x_edges[-1] - self.x_edges[0])

    @property
    def length_y(self) -> float:
        return float(self.y_edges[-1] - self.y_edges[0])

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.x_centers, self.y_centers)

    def nearest_cell(self, x: float, y: float) -> tuple[int, int]:
        return int(np.clip(np.searchsorted(self.y_centers, y), 0, self.ny - 1)), int(
            np.clip(np.searchsorted(self.x_centers, x), 0, self.nx - 1)
        )


def _outer_widths(
    distance: float, *, initial: float, ratio_max: float, width_max: float
) -> np.ndarray:
    """Choose the shortest geometric side mesh satisfying the frozen growth limits."""
    if distance <= 0:
        raise ValueError("regional boundary distance must be positive")
    for count in range(1, int(np.ceil(distance / initial)) + 1):
        if count * initial > distance:
            break
        low, high = 1.0, ratio_max
        if initial * (high**count - 1) / max(high - 1, 1e-15) < distance:
            continue
        for _ in range(80):
            mid = (low + high) / 2
            total = (
                initial * count if abs(mid - 1) < 1e-14 else initial * (mid**count - 1) / (mid - 1)
            )
            if total < distance:
                low = mid
            else:
                high = mid
        widths = initial * high ** np.arange(count)
        if widths[-1] <= width_max + 1e-12:
            return widths
    raise RuntimeError("regional mesh cannot satisfy frozen growth/width limits")


def regional_grid_from_config(config: dict, boundary_delta_multiplier: int) -> RegionalGrid:
    """Construct one explicit production, reference, or ROI-fine regional grid."""
    physics = config["physics"]
    region = physics["regional_domain"]
    grid = grid_from_config(config)
    roi_cells, roi_dx = grid.nx, grid.dx
    ratio_max = float(region["outer_growth_ratio_max"])
    width_max = float(region["outer_cell_width_max_m"])
    prior = physics["transmissivity"]
    if prior["unit_convention"] != "UNIT_CONVENTION_VERIFIED":
        raise RuntimeError("verified transmissivity units are required")
    from .protocol import ordered_frequencies

    omega = ordered_frequencies(config)[0]
    diffusivity = float(prior["reference_m2s"]) / float(physics["storage_coefficient"])
    delta = float(np.sqrt(2 * diffusivity / omega))
    r_max = float(
        max(
            physics["observations"]["candidate_networks"][
                physics["observations"]["selected_network"]
            ]["radii_m"]
        )
    )
    clearance = float(boundary_delta_multiplier) * delta
    side_distance = clearance - (float(grid.length_x) / 2 - r_max)
    if side_distance <= 0:
        raise ValueError("boundary clearance cannot place the outer boundary beyond the ROI")
    side = _outer_widths(side_distance, initial=roi_dx, ratio_max=ratio_max, width_max=width_max)
    core = np.full(roi_cells, roi_dx)
    widths = np.concatenate((side[::-1], core, side))
    edges = np.concatenate(([0.0], np.cumsum(widths)))
    roi_start = len(side)
    roi = slice(roi_start, roi_start + roi_cells)
    return RegionalGrid(
        edges,
        edges.copy(),
        (roi, roi),
        "base",
        r_max,
        delta,
        int(boundary_delta_multiplier),
        clearance,
    )


def extract_roi(values: np.ndarray, grid: RegionalGrid) -> np.ndarray:
    """Return the central inversion ROI without imposing an artificial interface condition."""
    return np.asarray(values)[grid.roi_slice]


def embed_roi_field(ln_t: np.ndarray, grid: RegionalGrid, config: dict) -> np.ndarray:
    """Place an ROI realization in the known Y=0 exterior without any edge condition."""
    field = np.asarray(ln_t, float)
    roi_shape = (
        grid.roi_slice[0].stop - grid.roi_slice[0].start,
        grid.roi_slice[1].stop - grid.roi_slice[1].start,
    )
    if field.shape != roi_shape:
        raise ValueError("ROI field and regional ROI mesh must have the same shape")
    result = np.full(
        grid.shape, float(config["physics"]["transmissivity"]["mean"]), dtype=field.dtype
    )
    result[grid.roi_slice] = field
    return result


def regional_scene_well(grid: RegionalGrid, well: Well) -> Well:
    """Map an ROI coordinate to the central regional coordinate system."""
    return Well(
        well.well_id,
        well.x + float(grid.x_edges[grid.roi_slice[1].start]),
        well.y + float(grid.y_edges[grid.roi_slice[0].start]),
    )


@dataclass(frozen=True)
class Well:
    well_id: str
    x: float
    y: float


def grid_from_config(config: dict) -> StructuredGrid:
    d = config["physics"]["domain"]
    return StructuredGrid(**d)


def p3_well(config: dict) -> Well:
    p = config["physics"]["pumping"]
    return Well(p["well_id"], p["x"], p["y"])


def transmissivity_from_log_ratio(log_ratio: np.ndarray, config: dict) -> np.ndarray:
    """The sole Y=ln(T/T0) to SI transmissivity conversion for this study."""
    return float(config["physics"]["transmissivity"]["reference_m2s"]) * np.exp(
        np.asarray(log_ratio, float)
    )


def observation_wells(config: dict, network: str | None = None) -> list[Well]:
    """Return a deterministic three-ring receiver design; the pumping well is excluded."""
    spec = config["physics"]["observations"]
    selected = network or spec.get("selected_network") or spec["selection"]["reference_network"]
    if selected not in spec["candidate_networks"]:
        raise ValueError("receiver network is not a configured physical design")
    design = spec["candidate_networks"][selected]
    pump = p3_well(config)
    wells = []
    for radius, offset in zip(design["radii_m"], design["azimuth_offsets_deg"]):
        for azimuth in np.arange(int(design["wells_per_ring"]), dtype=float) * 360 / int(
            design["wells_per_ring"]
        ) + float(offset):
            angle = np.deg2rad(azimuth)
            wells.append(
                Well(
                    f"O{len(wells) + 1:02d}",
                    pump.x + float(radius) * np.cos(angle),
                    pump.y + float(radius) * np.sin(angle),
                )
            )
    return wells


def source_vector(grid: StructuredGrid, well: Well, rate_m3s: float) -> np.ndarray:
    """Conservatively deposit a point source at physical coordinates on cell centres."""
    if rate_m3s <= 0:
        raise ValueError("source rate must be positive")
    fx, fy = well.x / grid.dx - 0.5, well.y / grid.dy - 0.5
    if not (0 <= fx <= grid.nx - 1 and 0 <= fy <= grid.ny - 1):
        raise ValueError("point source must lie within the cell-centre support")
    x0, y0 = int(np.floor(fx)), int(np.floor(fy))
    x1, y1 = min(x0 + 1, grid.nx - 1), min(y0 + 1, grid.ny - 1)
    wx, wy = fx - x0, fy - y0
    weights = (
        (y0, x0, (1 - wy) * (1 - wx)),
        (y0, x1, (1 - wy) * wx),
        (y1, x0, wy * (1 - wx)),
        (y1, x1, wy * wx),
    )
    result = np.zeros(grid.shape)
    for iy, ix, weight in weights:
        result[iy, ix] += -rate_m3s * weight / (grid.dx * grid.dy)
    area = grid.dx * grid.dy
    mass = float(result.sum() * area)
    yy, xx = grid.mesh()
    centroid_x = float((result * xx).sum() * area / mass)
    centroid_y = float((result * yy).sum() * area / mass)
    if (
        not np.isclose(mass, -rate_m3s, rtol=0, atol=1e-15)
        or not np.isclose(centroid_x, well.x, rtol=0, atol=1e-12)
        or not np.isclose(centroid_y, well.y, rtol=0, atol=1e-12)
    ):
        raise AssertionError("conservative source deposition invariant failed")
    return result.ravel()


def source_support_cells(grid: StructuredGrid, well: Well) -> tuple[tuple[int, int], ...]:
    """Cell-centre support of :func:`source_vector`, for matched loss masking."""
    values = source_vector(grid, well, 1.0).reshape(grid.shape)
    return tuple(map(tuple, np.argwhere(values != 0)))


def _nonperiodic_covariance_spectrum(grid: StructuredGrid, prior: dict) -> np.ndarray:
    """Padded circulant embedding for the ROI Toeplitz exponential covariance."""
    ny, nx = 2 * grid.ny, 2 * grid.nx
    x = np.fft.fftfreq(nx, d=1 / nx) * grid.dx
    y = np.fft.fftfreq(ny, d=1 / ny) * grid.dy
    xx, yy = np.meshgrid(x, y)
    kernel = float(prior["variance"]) * np.exp(-np.hypot(xx, yy) / float(prior["corr_len_m"]))
    spectrum = np.fft.fft2(kernel).real
    if spectrum.min() < -1e-10:
        raise RuntimeError("padded covariance embedding is not positive semidefinite")
    return np.maximum(spectrum, 0.0)


def nonperiodic_covariance_action(config: dict, vector: np.ndarray) -> np.ndarray:
    """Apply the same zero-padded ROI covariance used for both GRF and KL."""
    grid = grid_from_config(config)
    values = np.asarray(vector, float).reshape(grid.shape)
    padded = np.zeros((2 * grid.ny, 2 * grid.nx))
    padded[: grid.ny, : grid.nx] = values
    result = np.fft.ifft2(
        np.fft.fft2(padded)
        * _nonperiodic_covariance_spectrum(grid, config["physics"]["transmissivity"])
    ).real
    return result[: grid.ny, : grid.nx].ravel()


def exponential_grf(config: dict, seed: int) -> np.ndarray:
    """Nonperiodic padded-circulant exponential GRF cropped to the fixed ROI."""
    grid = grid_from_config(config)
    prior = config["physics"]["transmissivity"]
    white = np.random.default_rng(seed).normal(size=(2 * grid.ny, 2 * grid.nx))
    draw = np.fft.ifft2(
        np.fft.fft2(white) * np.sqrt(_nonperiodic_covariance_spectrum(grid, prior))
    ).real
    return (float(prior["mean"]) + draw[: grid.ny, : grid.nx]).astype(np.float32)


def _harmonic(a: float, b: float) -> float:
    return 2 * a * b / max(a + b, 1e-30)


def regional_source_vector(grid: RegionalGrid, well: Well, rate_m3s: float) -> np.ndarray:
    """Conservative integrated [m3/s] source RHS for a regional finite-volume system."""
    if rate_m3s <= 0:
        raise ValueError("source rate must be positive")
    xc, yc = grid.x_centers, grid.y_centers
    if not (xc[0] <= well.x <= xc[-1] and yc[0] <= well.y <= yc[-1]):
        raise ValueError("source lies outside regional cell-centre support")
    ix1 = min(int(np.searchsorted(xc, well.x)), grid.nx - 1)
    iy1 = min(int(np.searchsorted(yc, well.y)), grid.ny - 1)
    ix0 = max(ix1 - 1, 0)
    iy0 = max(iy1 - 1, 0)
    wx = 0.0 if ix0 == ix1 else float((well.x - xc[ix0]) / (xc[ix1] - xc[ix0]))
    wy = 0.0 if iy0 == iy1 else float((well.y - yc[iy0]) / (yc[iy1] - yc[iy0]))
    result = np.zeros(grid.shape)
    for iy, ix, weight in (
        (iy0, ix0, (1 - wy) * (1 - wx)),
        (iy0, ix1, (1 - wy) * wx),
        (iy1, ix0, wy * (1 - wx)),
        (iy1, ix1, wy * wx),
    ):
        result[iy, ix] += -rate_m3s * weight
    mass = float(result.sum())
    xx, yy = grid.mesh()
    centroid_x = float((result * xx).sum() / mass)
    centroid_y = float((result * yy).sum() / mass)
    if (
        not np.isclose(mass, -rate_m3s, atol=1e-15)
        or not np.isclose(centroid_x, well.x, atol=1e-12)
        or not np.isclose(centroid_y, well.y, atol=1e-12)
    ):
        raise AssertionError("nonuniform source conservation invariant failed")
    return result.ravel()


def regional_source_metadata(grid: RegionalGrid, well: Well, rate_m3s: float) -> dict[str, object]:
    """Describe the integrated regional source used by every regional solve."""
    source = regional_source_vector(grid, well, rate_m3s).reshape(grid.shape)
    xx, yy = grid.mesh()
    integrated = float(source.sum())
    return {
        "requested_rate_m3s": float(rate_m3s),
        "integrated_rate_m3s": integrated,
        "centroid_x_m": float((source * xx).sum() / integrated),
        "centroid_y_m": float((source * yy).sum() / integrated),
        "support_cell_indices": np.argwhere(source != 0).astype(int).tolist(),
    }


def assemble_regional_steady(
    grid: RegionalGrid, transmissivity: np.ndarray, boundary_value: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Finite-volume stiffness on the regional grid with all outer Dirichlet faces."""
    t = np.asarray(transmissivity, float).reshape(grid.shape)
    wx, wy = grid.cell_width_x, grid.cell_width_y
    xc, yc = grid.x_centers, grid.y_centers
    rows = []
    cols = []
    values = []
    rhs = np.zeros(grid.nx * grid.ny)

    def add(row: int, col: int, value: float) -> None:
        rows.append(row)
        cols.append(col)
        values.append(value)

    for iy in range(grid.ny):
        for ix in range(grid.nx):
            row = iy * grid.nx + ix
            diag = 0.0
            for dy, dx, face, dist in (
                (0, -1, wy[iy], xc[ix] - grid.x_edges[ix]),
                (0, 1, wy[iy], grid.x_edges[ix + 1] - xc[ix]),
                (-1, 0, wx[ix], yc[iy] - grid.y_edges[iy]),
                (1, 0, wx[ix], grid.y_edges[iy + 1] - yc[iy]),
            ):
                jy, jx = iy + dy, ix + dx
                if 0 <= jy < grid.ny and 0 <= jx < grid.nx:
                    left_distance = (wx[ix] if dx else wy[iy]) / 2
                    right_distance = (wx[jx] if dx else wy[jy]) / 2
                    conductance = face / (left_distance / t[iy, ix] + right_distance / t[jy, jx])
                    diag += conductance
                    add(row, jy * grid.nx + jx, -conductance)
                else:
                    conductance = t[iy, ix] * face / dist
                    diag += conductance
                    rhs[row] += conductance * boundary_value
            add(row, row, diag)
    return sp.csr_matrix((values, (rows, cols)), shape=(grid.nx * grid.ny,) * 2), rhs


class RegionalFrequencySystem:
    """One field's exact FVM assembly; each frequency owns one short-lived LU."""

    def __init__(
        self,
        grid: RegionalGrid,
        transmissivity: np.ndarray,
        storage: float,
        source: np.ndarray,
        *,
        boundary_value: float,
    ):
        if not np.isfinite(storage) or storage <= 0:
            raise ValueError("storage must be positive")
        self.grid = grid
        if not np.isfinite(boundary_value):
            raise ValueError("outer boundary head must be finite")
        self.stiffness, boundary = assemble_regional_steady(grid, transmissivity, boundary_value)
        self.mass = sp.diags((float(storage) * grid.cell_areas).ravel(), format="csc")
        self.rhs = np.asarray(source, np.float64).reshape(-1) + boundary
        if self.rhs.shape != (grid.nx * grid.ny,) or not np.isfinite(self.rhs).all():
            raise ValueError("invalid integrated source")

    def solve(self, omega: float, *, derivative: bool = False):
        if not np.isfinite(omega) or omega <= 0:
            raise ValueError("omega must be finite and positive")
        factor = spla.splu(
            (self.stiffness.astype(np.complex128) + 1j * float(omega) * self.mass).tocsc()
        )
        response = factor.solve(self.rhs.astype(np.complex128))
        if derivative:
            sensitivity = factor.solve(-1j * float(omega) * (self.mass @ response))
            return response.reshape(self.grid.shape), sensitivity.reshape(self.grid.shape)
        return response.reshape(self.grid.shape)


def regional_transfer_system(config: dict, ln_t: np.ndarray) -> RegionalFrequencySystem:
    selected = config["physics"]["regional_domain"].get("selected_boundary_delta_multiplier")
    if selected is None:
        raise ValueError("DOMAIN_FREEZE_REQUIRED")
    grid = regional_grid_from_config(config, int(selected))
    field = embed_roi_field(ln_t, grid, config)
    source = regional_source_vector(
        grid,
        regional_scene_well(grid, p3_well(config)),
        float(config["physics"]["pumping"]["rate_m3s"]),
    )
    return RegionalFrequencySystem(
        grid,
        transmissivity_from_log_ratio(field, config),
        float(config["physics"]["storage_coefficient"]),
        source,
        boundary_value=config["physics"]["regional_domain"]["outer_dirichlet_perturbation_head"],
    )


def reference_frequency_response(
    config: dict, omegas: np.ndarray, *, stop_request=None
) -> dict[str, object]:
    """Prior-mean reference only; bounded assembly reuse, never a truth-field argument."""
    import json

    system = _mean_reference_system(
        json.dumps(
            {"physics": config["physics"], "frequency_design": config["frequency_design"]},
            sort_keys=True,
            allow_nan=False,
        )
    )
    grid = system.grid
    wells = [regional_scene_well(grid, w) for w in observation_wells(config)]
    frequency = np.asarray(omegas, float).reshape(-1)
    response = []
    derivative = []
    rate = -float(config["physics"]["pumping"]["rate_m3s"])
    for omega in frequency:
        if stop_request:
            stop_request.check()
        g, dg = system.solve(float(omega), derivative=True)
        if stop_request:
            stop_request.check()
        response.append(sample_at_regional_wells(g, grid, wells) / rate)
        derivative.append(sample_at_regional_wells(dg, grid, wells) / rate)
    values = np.asarray(response).T
    changes = np.asarray(derivative).T
    packed = np.zeros((2 * values.size, len(frequency)))
    for tone in range(len(frequency)):
        packed[2 * (np.arange(len(wells)) * len(frequency) + tone), tone] = changes[:, tone].real
        packed[2 * (np.arange(len(wells)) * len(frequency) + tone) + 1, tone] = changes[
            :, tone
        ].imag
    return {
        "transfer_wells": values,
        "log_frequency_jacobian": packed,
        "reference": {
            "kind": "PRIOR_MEAN_ALPHA_ZERO",
            "mean_Y": float(config["physics"]["transmissivity"]["mean"]),
            "scene_id": config["physics"]["scene_id"],
            "omegas_rad_s": frequency.tolist(),
            "physical_config": json.loads(json.dumps(config["physics"], allow_nan=False)),
            "frequency_design": json.loads(json.dumps(config["frequency_design"], allow_nan=False)),
            "source": "REGIONAL_FVM_EXACT_LOG_FREQUENCY_DERIVATIVE",
            "well_coordinates_m": [(w.x, w.y) for w in observation_wells(config)],
        },
    }


@lru_cache(maxsize=1)
def _mean_reference_system(design_json: str) -> RegionalFrequencySystem:
    import json

    config = json.loads(design_json)
    grid = grid_from_config(config)
    # ponytail: one reference assembly, no cached LU; exact frequencies always refactor.
    return regional_transfer_system(
        config, np.full(grid.shape, float(config["physics"]["transmissivity"]["mean"]))
    )


def sample_at_regional_wells(
    field: np.ndarray, grid: RegionalGrid, wells: list[Well]
) -> np.ndarray:
    """Bilinear physical-coordinate sampling for the regional solver and replay."""
    values = np.asarray(field)
    xc, yc = grid.x_centers, grid.y_centers
    if values.shape != grid.shape:
        raise ValueError("field shape must match the regional grid")
    result = []
    for well in wells:
        if not (xc[0] <= well.x <= xc[-1] and yc[0] <= well.y <= yc[-1]):
            raise ValueError(f"well {well.well_id} is outside the regional support")
        ix1 = min(int(np.searchsorted(xc, well.x)), grid.nx - 1)
        iy1 = min(int(np.searchsorted(yc, well.y)), grid.ny - 1)
        ix0 = max(ix1 - 1, 0)
        iy0 = max(iy1 - 1, 0)
        wx = 0.0 if ix0 == ix1 else (well.x - xc[ix0]) / (xc[ix1] - xc[ix0])
        wy = 0.0 if iy0 == iy1 else (well.y - yc[iy0]) / (yc[iy1] - yc[iy0])
        result.append(
            (1 - wx) * (1 - wy) * values[iy0, ix0]
            + wx * (1 - wy) * values[iy0, ix1]
            + (1 - wx) * wy * values[iy1, ix0]
            + wx * wy * values[iy1, ix1]
        )
    return np.asarray(result)


def simulate_p3_transfer(
    config: dict,
    ln_t: np.ndarray,
    omegas: np.ndarray,
    *,
    stop_request=None,
) -> dict[str, np.ndarray]:
    """Authoritative regional P3 forward case; production blocks before domain freeze."""
    selected = config["physics"]["regional_domain"].get("selected_boundary_delta_multiplier")
    if selected is None:
        raise RuntimeError(
            "DOMAIN_FREEZE_REQUIRED: choose a converged regional candidate before data generation"
        )
    if config["physics"]["observations"].get("selected_network") is None:
        raise RuntimeError(
            "RECEIVER_NETWORK_FREEZE_REQUIRED: select a DEV physical-information receiver network before data generation"
        )
    system = regional_transfer_system(config, ln_t)
    grid = system.grid
    pump = regional_scene_well(grid, p3_well(config))
    wells = [regional_scene_well(grid, well) for well in observation_wells(config)]
    rate = config["physics"]["pumping"]["rate_m3s"]
    source_metadata = regional_source_metadata(grid, pump, rate)
    fields = []
    for omega in np.asarray(omegas, float):
        if stop_request:
            stop_request.check()
        fields.append(system.solve(float(omega)))
        if stop_request:
            stop_request.check()
    complex_fields = np.stack(fields)
    roi_fields = np.stack([extract_roi(values, grid) for values in complex_fields])
    well_response = np.stack(
        [sample_at_regional_wells(values, grid, wells) for values in complex_fields]
    )
    q = np.full(len(complex_fields), -config["physics"]["pumping"]["rate_m3s"], dtype=float)
    result = {
        "scene_id": np.asarray(config["physics"]["scene_id"]),
        "transfer_field": roi_fields / q[:, None, None],
        "transfer_wells": well_response / q[:, None],
        "source_coefficients": q.astype(complex),
        "observation_locations_m": np.asarray(
            [(well.x, well.y) for well in observation_wells(config)], float
        ),
        "regional_grid_x_edges_m": grid.x_edges,
        "regional_grid_y_edges_m": grid.y_edges,
        "regional_grid_variant": np.asarray(grid.variant),
        "source_requested_rate_m3s": np.asarray(source_metadata["requested_rate_m3s"]),
        "source_integrated_rate_m3s": np.asarray(source_metadata["integrated_rate_m3s"]),
        "source_centroid_xy_m": np.asarray(
            (source_metadata["centroid_x_m"], source_metadata["centroid_y_m"])
        ),
        "source_support_cell_indices": np.asarray(source_metadata["support_cell_indices"], int),
    }
    return result


def new_source_response(config, ln_t, source, wells, omegas, *, stop_request=None):
    """Replay the same estimated field with a different numerical source well."""
    multiplier = config["physics"]["regional_domain"]["selected_boundary_delta_multiplier"]
    grid = regional_grid_from_config(config, multiplier)
    source = regional_scene_well(grid, source)
    rate = config["physics"]["pumping"]["rate_m3s"]
    rhs = regional_source_vector(grid, source, rate)
    transmissivity = transmissivity_from_log_ratio(embed_roi_field(ln_t, grid, config), config)
    system = RegionalFrequencySystem(
        grid,
        transmissivity,
        config["physics"]["storage_coefficient"],
        rhs,
        boundary_value=config["physics"]["regional_domain"]["outer_dirichlet_perturbation_head"],
    )
    targets = [regional_scene_well(grid, well) for well in wells]
    response = []
    for omega in omegas:
        if stop_request:
            stop_request.check()
        response.append(
            sample_at_regional_wells(system.solve(float(omega)), grid, targets) / (-rate)
        )
    return np.asarray(response).T, regional_source_metadata(grid, source, rate)


def new_source_geometry(config):
    """Select the frozen opposing outer-ring sources and their common receivers."""
    from itertools import combinations

    wells = observation_wells(config)
    xy = np.asarray([(well.x, well.y) for well in wells])
    pump = p3_well(config)
    radii = np.linalg.norm(xy - [pump.x, pump.y], axis=1)
    outer = np.flatnonzero(np.isclose(radii, radii.max(), rtol=0, atol=1e-10))
    pairs = list(combinations(outer, 2))
    distances = np.asarray([np.linalg.norm(xy[i] - xy[j]) for i, j in pairs])
    selected = min(
        pair
        for pair, distance in zip(pairs, distances)
        if np.isclose(distance, distances.max(), rtol=0, atol=1e-10)
    )
    sources = tuple(wells[i] for i in selected)
    receivers = [well for i, well in enumerate(wells) if i not in selected]
    return sources, receivers


def synthesize_head_series(
    pump_coefficients: np.ndarray,
    transfer_coefficients: np.ndarray,
    omegas: np.ndarray,
    time_s: np.ndarray,
) -> np.ndarray:
    """Analytical multitone reconstruction, returned as [well,time] metres."""
    q = np.asarray(pump_coefficients, complex).reshape(-1)
    g = np.asarray(transfer_coefficients, complex)
    omega = np.asarray(omegas, float).reshape(-1)
    time = np.asarray(time_s, float).reshape(-1)
    if g.shape[-1] != len(omega) or len(q) != len(omega):
        raise ValueError("coefficient frequency axes disagree")
    return np.real(np.einsum("f,wf,tf->wt", q, g, np.exp(1j * time[:, None] * omega[None, :])))
