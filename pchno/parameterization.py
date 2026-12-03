"""Truncated Karhunen–Loève expansion of the geostatistical prior covariance."""

from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import json
import numpy as np
import scipy.sparse.linalg as spla
from .common import file_sha256
from .physics import grid_from_config, nonperiodic_covariance_action
from .protocol import canonical_splits


def covariance_action(config: dict, vector: np.ndarray) -> np.ndarray:
    return nonperiodic_covariance_action(config, vector)


@dataclass(frozen=True)
class KLBasis:
    """Prior-covariance KL basis."""

    eigenvalues: np.ndarray
    vectors: np.ndarray
    metadata: dict

    @property
    def rank(self) -> int:
        return len(self.eigenvalues)

    @property
    def mean(self) -> float:
        return float(self.metadata["mean_lnT"])

    def truncated(self, rank: int) -> "KLBasis":
        if not 1 <= rank <= self.rank:
            raise ValueError("invalid truncated rank")
        values = self.eigenvalues[:rank]
        metadata = {
            **self.metadata,
            "requested_rank": int(rank),
            "effective_rank": int(np.sum(values > np.finfo(float).eps * max(values.max(), 1.0))),
            "eigenvalues": values.tolist(),
            "retained_variance": float(
                values.sum()
                / (self.vectors.shape[0] * float(self.metadata.get("prior_variance", 1.0)))
            ),
        }
        return replace(self, eigenvalues=values, vectors=self.vectors[:, :rank], metadata=metadata)

    def project(self, fields: np.ndarray) -> np.ndarray:
        values = np.asarray(fields, float)
        flat = values.reshape((-1, self.vectors.shape[0])) - self.mean
        return (flat @ self.vectors) / np.sqrt(np.maximum(self.eigenvalues, 1e-30))

    def reconstruct(self, alpha: np.ndarray) -> np.ndarray:
        coordinates = np.asarray(alpha, float).reshape((-1, self.rank))
        return (
            self.mean + (coordinates * np.sqrt(np.maximum(self.eigenvalues, 0))) @ self.vectors.T
        ).reshape((-1, *self.metadata["shape"]))

    @staticmethod
    def prior(alpha: np.ndarray) -> np.ndarray:
        return 0.5 * np.sum(np.asarray(alpha, float) ** 2, axis=-1)


def build_kl_basis(config: dict, rank: int) -> KLBasis:
    """Solve the covariance eigenproblem without forming a dense covariance matrix."""
    if not config["runtime"].get("synthetic_fixture"):
        raise ValueError("load the frozen basis for the formal experiment")
    if rank not in config["kl"]["candidate_ranks"]:
        raise ValueError("rank must be a configured candidate")
    grid = grid_from_config(config)
    count = grid.nx * grid.ny
    if rank >= count:
        raise ValueError("KL rank must be smaller than the spatial dimension")
    operator = spla.LinearOperator(
        (count, count), matvec=lambda vector: covariance_action(config, vector), dtype=float
    )
    values, vectors = spla.eigsh(operator, k=rank, which="LA", v0=np.ones(count))
    order = np.argsort(values)[::-1]
    eigenvalues = np.maximum(values[order], 0)
    prior = config["physics"]["transmissivity"]
    metadata = {
        "scene_id": config["physics"]["scene_id"],
        "shape": grid.shape,
        "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx, "dy_m": grid.dy},
        "mean_lnT": float(prior["mean"]),
        "kernel": prior["covariance"],
        "prior_variance": float(prior["variance"]),
        "correlation_length_m": float(prior["corr_len_m"]),
        "covariance_action_version": "NONPERIODIC_PADDED_CIRCULANT_V1",
        "requested_rank": int(rank),
        "effective_rank": int(
            np.sum(eigenvalues > np.finfo(float).eps * max(eigenvalues.max(), 1.0))
        ),
        "eigenvalues": eigenvalues.tolist(),
        "retained_variance": float(
            eigenvalues.sum() / (grid.nx * grid.ny * float(prior["variance"]))
        ),
        "method": "matrix_free_padded_circulant_toeplitz_covariance",
        "coordinate_convention": "lnT=mean+V sqrt(Lambda) alpha; alpha~N(0,I)",
    }
    return KLBasis(eigenvalues, vectors[:, order], metadata)


def save_kl_basis(path: str | Path, basis: KLBasis) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            eigenvalues=basis.eigenvalues,
            vectors=basis.vectors,
            mean_lnT=np.asarray(basis.mean),
        )
    temporary.replace(target)
    metadata_target = target.with_suffix(".json")
    metadata_temporary = metadata_target.with_suffix(".json.tmp")
    metadata_temporary.write_text(json.dumps(basis.metadata, indent=2) + "\n", encoding="utf-8")
    metadata_temporary.replace(metadata_target)


def load_kl_basis(path: str | Path) -> KLBasis:
    source = Path(path)
    with np.load(source, allow_pickle=False) as raw:
        values = np.array(raw["eigenvalues"])
        vectors = np.array(raw["vectors"])
        mean = float(raw["mean_lnT"])
    metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["mean_lnT"] != mean:
        raise ValueError("KL mean in metadata differs from the NPZ")
    return KLBasis(values, vectors, metadata)


def validate_basis(basis: KLBasis, config: dict) -> None:
    grid = grid_from_config(config)
    prior = config["physics"]["transmissivity"]
    expected = {
        "scene_id": config["physics"]["scene_id"],
        "mean_lnT": float(prior["mean"]),
        "kernel": prior["covariance"],
        "prior_variance": float(prior["variance"]),
        "correlation_length_m": float(prior["corr_len_m"]),
        "covariance_action_version": "NONPERIODIC_PADDED_CIRCULANT_V1",
        "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx, "dy_m": grid.dy},
    }
    if (
        any(basis.metadata.get(key) != value for key, value in expected.items())
        or tuple(basis.metadata.get("shape", ())) != grid.shape
        or basis.vectors.shape != (grid.nx * grid.ny, basis.rank)
    ):
        raise ValueError("KL basis metadata does not match the frozen scene/prior/grid identity")


def validate_nested_inverse_basis(
    inverse_basis: KLBasis, parent_basis: KLBasis, spec: dict
) -> None:
    rank = spec["rank"]
    if inverse_basis.rank != rank or parent_basis.rank != spec["parent_rank"]:
        raise ValueError("inverse/parent basis rank mismatch")
    if not np.array_equal(
        inverse_basis.eigenvalues, parent_basis.eigenvalues[:rank]
    ) or not np.array_equal(inverse_basis.vectors, parent_basis.vectors[:, :rank]):
        raise ValueError("inverse basis is not the exact frozen design prefix")
    rank_metadata = {"requested_rank", "effective_rank", "eigenvalues", "retained_variance"}
    if {k: v for k, v in inverse_basis.metadata.items() if k not in rank_metadata} != {
        k: v for k, v in parent_basis.metadata.items() if k not in rank_metadata
    }:
        raise ValueError("inverse prefix changed physical prior/grid metadata")


def _basis_declaration(frozen):
    """Adapt the existing frozen document at its read boundary."""
    inverse = frozen["inverse_parameterization"]
    design = frozen.get("kl") or frozen["pca"]
    if inverse.get("schema_version") != 1 or inverse.get("kind") not in (
        "KL_PREFIX_OF_FROZEN_DESIGN_V1",
        "KL_PREFIX_OF_FROZEN_DESIGN_PCA_V1",
    ):
        raise ValueError("unsupported frozen KL declaration")
    return inverse, design


def load_formal_kl_basis(path, frozen, config, *, frozen_path=None, parent_path=None):
    """Verify both frozen artifacts and the exact child prefix before optimization."""
    contract = config.get("kl", {})
    checksum = file_sha256(path)
    if checksum != contract.get("inverse_basis_npz_sha256"):
        raise ValueError("artifact is not the frozen inverse KL basis")
    spec, design = _basis_declaration(frozen)
    basis = load_kl_basis(path)
    validate_basis(basis, config)
    rank, parent_rank = contract["inverse_rank"], contract["design_rank"]
    if not config["runtime"].get("synthetic_fixture"):
        count = config["protocol"]["optimizer_development_count"]
        expected_scope = {
            "field_ids": canonical_splits(config)["dev"][:count],
            "condition": config["protocol"]["single_tone_condition"],
            "tones": [0, 1, 2],
            "purpose": "METHOD_DEVELOPMENT_EXCLUDED_FROM_FINAL_E3_E4_PANEL",
        }
        if (
            spec["selection_scope"] != expected_scope
            or spec["selection_mode"] != "DEV_PAIRED_PLATEAU_V1"
            or spec["variance_retention_role"] != "DESCRIPTIVE_NOT_SELECTION_GATE"
        ):
            raise ValueError("frozen KL selection authority mismatch")
    authority = {
        "physical_design_id": config["physical_design_id"],
        "rank": basis.rank,
        "metadata": {k: v for k, v in basis.metadata.items() if k != "eigenvalues"},
    }
    if (
        frozen["design_id"] != config["physical_design_id"]
        or basis.rank != spec["rank"]
        or spec["rank"] != rank
        or spec["parent_rank"] != parent_rank
        or design["rank"] != parent_rank
        or spec.get("test_accessed") is not False
        or spec["basis_authority"] != authority
        or frozen.get("inverse_basis_authority", authority) != authority
    ):
        raise ValueError("frozen KL rank, design or metadata mismatch")
    if (
        not np.isfinite(basis.eigenvalues).all()
        or np.any(basis.eigenvalues <= 0)
        or not np.isfinite(basis.vectors).all()
        or not np.isfinite(basis.mean)
        or not np.array_equal(basis.eigenvalues, basis.metadata["eigenvalues"])
        or basis.metadata["requested_rank"] != rank
        or basis.metadata["effective_rank"] != rank
    ):
        raise ValueError("invalid frozen KL coefficients or metadata")
    if not np.allclose(basis.vectors.T @ basis.vectors, np.eye(rank), atol=1e-8, rtol=0):
        raise ValueError("frozen KL vectors are not orthonormal")
    if parent_path is None and frozen_path is not None:
        directory = Path(frozen_path).resolve().parent
        declared = Path(design["basis"].replace(chr(92), "/"))
        parent_path = next(
            (
                candidate
                for candidate in (directory / declared, directory.parent / declared)
                if candidate.is_file()
            ),
            None,
        )
    if parent_path is None:
        raise FileNotFoundError("the frozen parent KL basis is required")
    parent_checksum = file_sha256(parent_path)
    if parent_checksum != contract.get("design_basis_npz_sha256"):
        raise ValueError("artifact is not the frozen parent KL basis")
    parent = load_kl_basis(parent_path)
    validate_basis(parent, config)
    if (
        parent.eigenvalues.ndim != 1
        or not np.isfinite(parent.eigenvalues).all()
        or np.any(parent.eigenvalues <= 0)
        or not np.isfinite(parent.vectors).all()
        or not np.array_equal(parent.eigenvalues, parent.metadata["eigenvalues"])
        or parent.metadata["requested_rank"] != parent_rank
        or parent.metadata["effective_rank"] != parent_rank
    ):
        raise ValueError("invalid parent KL coefficients or metadata")
    validate_nested_inverse_basis(basis, parent, spec)
    return basis, {
        "sha256": checksum,
        "parent_sha256": parent_checksum,
        "rank": rank,
        "parent_rank": parent_rank,
        "physical_design_id": config["physical_design_id"],
        "parent_prefix_verified": "PASS",
    }
