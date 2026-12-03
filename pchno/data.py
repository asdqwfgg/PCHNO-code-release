"""Frozen frequency labels, deterministic batches, and pumping protocol inputs."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def label_physical_contract(config):
    p = config["physics"]
    return {
        "parameter": "Y=ln(T/T0)",
        "response": "UNIT_SIGNED_FLOW_TRANSFER",
        "transfer_units": "s/m^2",
        "steady_units": "m",
        "T0": p["transmissivity"]["reference_m2s"],
        "S": p["storage_coefficient"],
        "background_Y": p["transmissivity"]["mean"],
        "boundaries": p["boundaries"],
        "physical_design_id": config["physical_design_id"],
    }


class MainlineLabels:
    """Task-specific, exact-frequency readers over immutable dataset headers.

    Metadata planning never opens NPZ. Verification reads only the requested members.
    """

    def __init__(self, roots, config, domain, split, field_ids, *, cache_bytes=64 * 1024**2):
        from collections import OrderedDict

        if split not in ("train", "val", "dev"):
            raise ValueError("mainline labels do not open TEST")
        if cache_bytes < 0:
            raise ValueError("cache byte limit must be nonnegative")
        self.config = config
        self.domain = domain
        self.split = split
        self.field_ids = tuple(map(int, field_ids))
        if len(set(self.field_ids)) != len(self.field_ids):
            raise ValueError("duplicate selected field identity")
        self.datasets = []
        self.header_digests = {}
        self.cache = OrderedDict()
        self.cache_bytes = int(cache_bytes)
        self.cached_bytes = 0
        for root in roots:
            root = Path(root).resolve()
            if root in self.header_digests:
                raise ValueError("duplicate dataset directory")
            raw = (root / "dataset.json").read_bytes()
            header = json.loads(raw)
            if (
                header.get("split") != split
                or header.get("scene_id") != config["physics"]["scene_id"]
                or header.get("design_id") != config.get("physical_design_id")
                or header.get("frequency_design_id") != domain["frequency_design_id"]
                or header.get("dataset_type") not in ("operator", "protocol_record")
                or bool(header.get("implementation_only"))
                != bool(config.get("runtime", {}).get("implementation_only", False))
            ):
                raise ValueError(f"dataset identity/type mismatch: {root}")
            ids = header["field_ids"]
            if (
                len(set(ids)) != len(ids)
                or header.get("selected_network")
                != config["physics"]["observations"]["selected_network"]
            ):
                raise ValueError("dataset field/network identity mismatch")
            if header.get("physical_contract") is not None and header[
                "physical_contract"
            ] != label_physical_contract(config):
                raise ValueError("label Y/units/physical contract mismatch")
            self.datasets.append((root, header, set(ids)))
            self.header_digests[root] = hashlib.sha256(raw).hexdigest()
        self.datasets.sort(
            key=lambda item: 0
            if item[1].get("protocol_id") == "P3"
            else 1
            if item[1].get("protocol_id", "") in ("P1-L", "P1-M", "P1-H")
            else 2
        )

    def declarations(self):
        keys = (
            "scene_id",
            "design_id",
            "frequency_design_id",
            "dataset_type",
            "protocol_id",
            "time_grid_samples",
            "time_semantics",
            "observation_model",
            "defect_version",
            "omegas_rad_s",
            "physical_contract",
        )
        return [{k: header.get(k) for k in keys} for _, header, _ in self.datasets]

    def __getstate__(self):
        from collections import OrderedDict

        state = self.__dict__.copy()
        state["cache"] = OrderedDict()
        state["cached_bytes"] = 0
        return state

    def _member(self, path, name):
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, name)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        with np.load(path, allow_pickle=False) as row:
            value = np.asarray(row[name])
        if value.dtype.kind == "O":
            raise ValueError("object arrays are not labels")
        value.setflags(write=False)
        if value.nbytes <= self.cache_bytes:
            while self.cache and self.cached_bytes + value.nbytes > self.cache_bytes:
                _, old = self.cache.popitem(last=False)
                self.cached_bytes -= old.nbytes
            self.cache[key] = value
            self.cached_bytes += value.nbytes
        return value

    def _case(self, root, header, field_id, *, include_field=True):
        if field_id not in self.field_ids:
            raise ValueError("field is outside the selected task scope")
        path = root / f"case_{field_id:05d}.npz"
        for key, value in [
            ("field_id", field_id),
            ("scene_id", header["scene_id"]),
            ("design_id", header["design_id"]),
            ("frequency_design_id", header["frequency_design_id"]),
            ("dataset_type", header["dataset_type"]),
            ("implementation_only", bool(header["implementation_only"])),
        ]:
            if self._member(path, key).item() != value:
                raise ValueError(f"case {key} mismatch")
        physics = self.config["physics"]
        shape = (physics["domain"]["ny"], physics["domain"]["nx"])
        from .physics import regional_grid_from_config, observation_wells

        grid = regional_grid_from_config(
            self.config, int(physics["regional_domain"]["selected_boundary_delta_multiplier"])
        )
        for name, expected in [
            ("regional_grid_x_edges_m", grid.x_edges),
            ("regional_grid_y_edges_m", grid.y_edges),
            (
                "observation_locations_m",
                np.asarray([(w.x, w.y) for w in observation_wells(self.config)]),
            ),
            (
                "source_centroid_xy_m",
                np.asarray(
                    [
                        physics["pumping"]["x"] + grid.x_edges[grid.roi_slice[1].start],
                        physics["pumping"]["y"] + grid.y_edges[grid.roi_slice[0].start],
                    ]
                ),
            ),
        ]:
            actual = self._member(path, name)
            if actual.shape != expected.shape or not np.allclose(
                actual, expected, rtol=1e-12, atol=1e-12
            ):
                raise ValueError(f"physical label geometry mismatch: {name}")
        expected = -float(physics["pumping"]["rate_m3s"])
        if not np.isclose(
            self._member(path, "source_integrated_rate_m3s").item(), expected, rtol=1e-12, atol=0
        ):
            raise ValueError("physical label source mismatch")
        field = self._member(path, "lnT") if include_field else None
        if include_field and (
            field.shape != shape
            or field.dtype not in (np.float32, np.float64)
            or not np.isfinite(field).all()
        ):
            raise ValueError("invalid Y label")
        return path, field

    def nominal(self, field_id, omega):
        candidates = []
        for root, header, ids in self.datasets:
            frequencies = header.get("stored_frequencies_by_field", {}).get(
                str(field_id), header["omegas_rad_s"]
            )
            if field_id in ids and float(omega) in frequencies:
                candidates.append((root, header))
        failures = []
        for root, header in candidates:
            try:
                path, field = self._case(root, header, field_id)
                frequencies = self._member(path, "omegas")
                indices = np.flatnonzero(frequencies == float(omega))
                if not np.array_equal(field, self.field(field_id)):
                    raise ValueError("same field identity has inconsistent Y arrays")
                if len(indices) != 1:
                    raise ValueError("exact frequency missing or duplicated")
                full = self._member(path, "transfer_field")
                wells = self._member(path, "transfer_wells")
                index = int(indices[0])
                if (
                    full.shape != (len(frequencies), *field.shape)
                    or wells.shape != (len(frequencies), header["well_count"])
                    or full.dtype != np.complex128
                    or wells.dtype != np.complex128
                    or not np.isfinite(full[index]).all()
                    or not np.isfinite(wells[index]).all()
                ):
                    raise ValueError("nominal response axes/complex128 precision invalid")
                return {
                    "status": "VERIFIED_REUSABLE",
                    "field": field,
                    "transfer_field": full[index],
                    "transfer_wells": wells[index],
                    "source_path": path,
                }
            except (FileNotFoundError, KeyError, ValueError, OSError) as error:
                failures.append(f"{root.name}: {type(error).__name__}: {error}")
        return {"status": "MISSING", "reasons": failures}

    def field(self, field_id):
        errors = []
        for root, header, ids in self.datasets:
            if field_id in ids:
                try:
                    return self._case(root, header, field_id)[1]
                except (OSError, ValueError, KeyError) as error:
                    errors.append(str(error))
        raise ValueError(f"no verified field {field_id}: {errors}")


class StreamingMoments:
    """Stable parallel-variance merge; no full collection of labels."""

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, values):
        value = np.asarray(values, np.float64).reshape(-1)
        if not len(value) or not np.isfinite(value).all():
            raise ValueError("invalid normalization values")
        n = len(value)
        mean = float(value.mean())
        m2 = float(np.sum((value - mean) ** 2))
        self.merge(n, mean, m2)

    def merge(self, n, mean, m2):
        if n <= 0 or not np.isfinite([n, mean, m2]).all() or m2 < 0:
            raise ValueError("invalid moment summary")
        delta = mean - self.mean
        total = self.count + n
        self.m2 += m2 + delta**2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    @property
    def std(self):
        if self.count == 0:
            raise ValueError("empty normalization")
        result = float(np.sqrt(self.m2 / self.count))
        if result <= 0 or not np.isfinite(result):
            raise ValueError("degenerate normalization")
        return result


class FrequencyLabelDataset:
    def __init__(self, store, support, channel):
        if channel not in (0, 1, 2):
            raise ValueError("frequency task requires a channel")
        self.store = store
        delta = support["train_delta"] if store.split == "train" else support["val_delta"]
        self.omegas = [float(support["centers_rad_s"][channel] * np.exp(d)) for d in delta]
        self.per_field = len(self.omegas)

    def __len__(self):
        return len(self.store.field_ids) * self.per_field

    def __getitem__(self, index):
        field_id = self.store.field_ids[index // self.per_field]
        slot = index % self.per_field
        value = self.store.nominal(field_id, self.omegas[slot])
        if value["status"] != "VERIFIED_REUSABLE":
            raise ValueError(
                f"missing exact frequency label {field_id}, {self.omegas[slot]}: {value.get('reasons', [])}"
            )
        return {
            "field": value["field"],
            "target": value["transfer_field"],
            "wells": value["transfer_wells"],
            "omega": self.omegas[slot],
            "field_id": field_id,
            "source_path": value["source_path"],
        }


class EpochFieldSampler:
    """Persistent loader sampler; permute fields once, visit every condition/node once."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch, start=0):
        if not 0 <= start <= len(self.dataset):
            raise ValueError("sampler cursor outside dataset")
        self.epoch = int(epoch)
        self.start = int(start)

    def __len__(self):
        return len(self.dataset) - self.start

    def __iter__(self):
        fields = np.random.default_rng(self.seed + self.epoch).permutation(
            len(self.dataset.store.field_ids)
        )
        return iter(
            [
                int(i) * self.dataset.per_field + j
                for i in fields
                for j in range(self.dataset.per_field)
            ][self.start :]
        )


def collate_frequency(records):
    import torch

    fields = torch.from_numpy(np.stack([r["field"] for r in records]).astype(np.float32))[:, None]
    full = np.stack([r["target"] for r in records])
    wells = np.stack([r["wells"] for r in records])
    return {
        "field": fields,
        "target": torch.from_numpy(np.stack((full.real, full.imag), 1).astype(np.float32)),
        "wells": torch.from_numpy(np.stack((wells.real, wells.imag), -1).astype(np.float32)),
        "omega": torch.tensor([r["omega"] for r in records], dtype=torch.float32),
        "field_ids": [r["field_id"] for r in records],
    }


def source_cell_loss_mask(
    shape: tuple[int, int],
    source_cells: tuple[int, int] | tuple[tuple[int, int], ...],
    radius: int = 1,
) -> np.ndarray:
    """Mask the conservative source stencil and its requested neighbouring cells."""
    cells = (
        (source_cells,)
        if len(source_cells) == 2 and isinstance(source_cells[0], (int, np.integer))
        else source_cells
    )
    mask = np.ones(shape, dtype=bool)
    for iy, ix in cells:
        mask[max(0, iy - radius) : iy + radius + 1, max(0, ix - radius) : ix + radius + 1] = False
    return mask


def endpoint_excluded_time_grid(
    omegas: np.ndarray, cycles: int, samples_per_fast_period: int
) -> np.ndarray:
    """A physical analysis grid with no repeated endpoint."""
    omega = np.asarray(omegas, float).reshape(-1)
    if (
        not len(omega)
        or np.any(omega <= 0)
        or not np.isfinite(omega).all()
        or type(cycles) is not int
        or cycles < 1
        or type(samples_per_fast_period) is not int
        or samples_per_fast_period < 1
    ):
        raise ValueError("unfrozen time-grid request")
    window = cycles * 2 * np.pi / omega.min()
    count = int(np.ceil(window * omega.max() * samples_per_fast_period / (2 * np.pi)))
    return np.arange(max(count, 2), dtype=float) * (window / max(count, 2))


def commanded_pumping(time_s: np.ndarray, omegas: np.ndarray, q0_m3s: float) -> np.ndarray:
    omega = np.asarray(omegas, float).reshape(-1)
    time = np.asarray(time_s, float).reshape(-1)
    if not len(omega) or np.any(omega <= 0) or q0_m3s <= 0:
        raise ValueError("known positive pumping protocol required")
    return -float(q0_m3s) / len(omega) * np.cos(time[:, None] * omega[None, :]).sum(axis=1)
