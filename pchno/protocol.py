"""Controlled experiment identity, frequency support, and split validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

MAINLINE_METHOD = "PCHNO_3CHANNEL_FIXED_RSTAR_MAP"
MAINLINE_LIKELIHOOD = "TRANSFER_RESIDUAL_FIXED_REFERENCE"


def declaration_digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def ordered_frequencies(config):
    """The single low, mid, high ordering used at every runtime boundary."""
    design = config["frequency_design"]
    values = [float(design[channel]) for channel in ("low", "mid", "high")]
    if not np.isfinite(values).all() or values[0] <= 0 or np.any(np.diff(values) <= 0):
        raise ValueError("frequency anchors must be finite, positive and increasing")
    return values


def canonical_splits(config):
    result = {}
    start = 0
    for name, key in (("train", "train_max"), ("val", "val"), ("dev", "dev"), ("test", "test")):
        stop = start + config["splits"][key]
        result[name] = list(range(start, stop))
        start = stop
    return result


def validate_splits(config, document):
    splits = document["field_ids"]
    seen = set()
    for name in ("train", "val", "dev", "test"):
        ids = splits[name]
        if (
            any(type(i) is not int or i < 0 for i in ids)
            or len(set(ids)) != len(ids)
            or seen.intersection(ids)
        ):
            raise ValueError("invalid or overlapping split identities")
        seen.update(ids)
    if not config["runtime"].get("synthetic_fixture") and (
        splits != canonical_splits(config)
        or document.get("seed_namespace") != config["splits"]["seed_namespace"]
    ):
        raise ValueError("split differs from the frozen design")
    return splits


def select_training_fields(
    split_document: dict, field_count: int | None = None, selection_seed: int | None = None
) -> dict:
    """A single nested, label-independent selection shared by every task."""
    sets = split_document["field_ids"]
    pool = np.asarray(sets["train"])
    if (
        pool.ndim != 1
        or pool.dtype.kind not in "iu"
        or not len(pool)
        or np.any(pool < 0)
        or len(np.unique(pool)) != len(pool)
    ):
        raise ValueError("invalid TRAIN identity pool")
    if any(
        set(map(int, pool)) & set(map(int, sets.get(name, []))) for name in ("val", "dev", "test")
    ):
        raise ValueError("TRAIN split overlap")
    if isinstance(field_count, bool) or (
        field_count is not None
        and (not isinstance(field_count, (int, np.integer)) or not 1 <= field_count <= len(pool))
    ):
        raise ValueError("field-count must be within the TRAIN pool")
    if not isinstance(selection_seed, (int, np.integer)) or selection_seed < 0:
        raise ValueError("selection seed must be a nonnegative integer")
    count = len(pool) if field_count is None else int(field_count)
    chosen = np.random.default_rng(int(selection_seed)).permutation(np.sort(pool))[:count].tolist()
    return {
        "selection_seed": int(selection_seed),
        "field_count": count,
        "selected_field_ids": chosen,
        "train_parent_count": len(pool),
        "selection_rule": "SORTED_TRAIN_SEEDED_PERMUTATION_PREFIX",
        "h_ref_source": "FROZEN_FULL_TRAIN_PARENT_POOL",
    }


def mainline_support(config: dict, domain: dict) -> dict:
    """One registered support contract; physical frequency design is not rewritten."""
    if config.get("method") != MAINLINE_METHOD or config.get("likelihood") != MAINLINE_LIKELIHOOD:
        raise ValueError("explicit three-channel method and likelihood are required")
    if domain["frequency_design_id"] != config["protocol"].get(
        "frequency_design_id", domain["frequency_design_id"]
    ):
        raise ValueError("frequency domain identity differs from the frozen design")
    protocols = domain["PROTOCOLS"]
    centers = []
    for name in ("P1-L", "P1-M", "P1-H"):
        values = protocols[name]
        if len(values) != 1:
            raise ValueError("each center protocol must have exactly one tone")
        centers.append(float(values[0]))
    if (
        centers != list(protocols["P3"])
        or not np.isfinite(centers).all()
        or np.any(np.diff(centers) <= 0)
    ):
        raise ValueError("P3 and center protocols disagree")
    if centers != ordered_frequencies(config):
        raise ValueError("protocol centers differ from the frozen physical anchors")
    a = float(np.log(config["local_support"]["frequency_ratio"]))
    train_nodes = [-a, 0.0, a]
    validation_nodes = [
        -a / 2,
        a / 2,
        *(float(np.log(ratio)) for ratio in config["protocol"]["validation_frequency_ratios"]),
    ]
    if (
        set(train_nodes).intersection(validation_nodes)
        or len(set(validation_nodes)) != len(validation_nodes)
        or any(not -a < node < a for node in validation_nodes)
    ):
        raise ValueError("validation nodes must be distinct holdouts within the trained support")
    return {
        "version": 1,
        "method": MAINLINE_METHOD,
        "likelihood": MAINLINE_LIKELIHOOD,
        "physical_frequency_design_id": domain["frequency_design_id"],
        "centers_rad_s": centers,
        "train_delta": train_nodes,
        "val_delta": validation_nodes,
        "reference": "PRIOR_MEAN_ALPHA_ZERO",
        "coordinate_order": "well-frequency-ReIm",
    }


def mainline_identity(
    config: dict,
    domain: dict,
    split_document: dict,
    field_count: int | None = None,
    selection_seed: int | None = None,
) -> dict:
    support = mainline_support(config, domain)
    seed = config["local_support"]["selection_seed"] if selection_seed is None else selection_seed
    if not config.get("physical_design_id"):
        raise ValueError("physical design identity must reference the existing DEV freeze")
    return {
        "scene_id": config["physics"]["scene_id"],
        "physical_design_id": config["physical_design_id"],
        "support": support,
        "selection": select_training_fields(split_document, field_count, seed),
    }


def mainline_dev_scope(config, field_ids):
    expected = canonical_splits(config)["dev"]
    if field_ids != expected:
        raise ValueError("DEV scope must retain all frozen DEV identities")
    protocol = config["protocol"]
    seed = config["local_support"]["selection_seed"]
    pool = expected[protocol["optimizer_development_count"] :]
    panel = np.random.default_rng(seed).permutation(np.asarray(pool))[
        : protocol["inverse_panel_count"]
    ]
    routes = [
        {"condition": condition, "tones": tones}
        for condition in protocol["joint_conditions"]
        for tones in (
            [[0], [1], [2], [0, 1, 2]]
            if condition == protocol["single_tone_condition"]
            else [[0, 1, 2]]
        )
    ]
    return {"inverse_field_ids": panel.tolist(), "inverse_routes": routes}


def project_contract(value, required):
    """Read only retained fields from older external declarations."""
    if isinstance(required, dict) and isinstance(value, dict):
        return {key: project_contract(value.get(key), member) for key, member in required.items()}
    return value


def synthetic_config_path():
    return Path(__file__).with_name("configs") / "public_example.json"


def load_config(path: str | Path, *, bounded: bool = False, expected_sha256=None) -> dict[str, Any]:
    """Read an explicit configuration pinned to an independently supplied digest in formal mode."""
    from jsonschema import Draft202012Validator

    raw = Path(path).read_bytes()

    def distinct_keys(members):
        value = dict(members)
        if len(value) != len(members):
            raise ValueError("configuration contains a duplicate key")
        return value

    config = json.loads(raw, object_pairs_hook=distinct_keys)

    def finite(value):
        if isinstance(value, dict):
            return all(map(finite, value.values()))
        if isinstance(value, list):
            return all(map(finite, value))
        return not isinstance(value, float) or math.isfinite(value)

    if not finite(config):
        raise ValueError("configuration contains a nonfinite number")
    schema_path = synthetic_config_path().with_name("public_config.schema.json")
    errors = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8"))).iter_errors(
        config
    )
    failure = next(errors, None)
    if failure is not None:
        location = ".".join(map(str, failure.path)) or "root"
        raise ValueError(f"invalid configuration {location}: {failure.validator}")
    runtime = config["runtime"]
    if bounded:
        domain = config["physics"]["domain"]
        if (
            runtime.get("synthetic_fixture") is not True
            or runtime.get("implementation_only") is not True
            or not config["physics"]["scene_id"].startswith("SYNTHETIC_")
            or any(not 8 <= domain[key] <= 16 for key in ("nx", "ny"))
        ):
            raise ValueError("bounded mode requires an implementation-only synthetic 8–16 grid")
    else:
        if runtime.get("synthetic_fixture") or runtime.get("implementation_only"):
            raise ValueError("formal mode rejects implementation-only configurations")
        if config["training"]["source_mask_radius_cells"] is None:
            raise ValueError("formal training requires its frozen source mask radius")
        if (
            not isinstance(expected_sha256, str)
            or not re.fullmatch("[a-f0-9]{64}", expected_sha256)
            or hashlib.sha256(raw).hexdigest() != expected_sha256
        ):
            raise ValueError("formal configuration SHA256 mismatch or missing trusted digest")
        if "physical_design_id" in config:
            validate_design_identity(config["physical_design_id"], config["protocol"])
        ranks = config["kl"]
        if (
            not ranks["inverse_rank"]
            < ranks["design_rank"]
            < config["physics"]["domain"]["nx"] * config["physics"]["domain"]["ny"]
        ):
            raise ValueError("invalid formal KL ranks")
    if config["method"] != MAINLINE_METHOD or config["likelihood"] != MAINLINE_LIKELIHOOD:
        raise ValueError("unsupported method or likelihood")
    ordered_frequencies(config)
    protocol = config["protocol"]
    if (
        set(protocol["joint_conditions"]) != set(config["defects"])
        or protocol["single_tone_condition"] not in config["defects"]
    ):
        raise ValueError("inconsistent observation conditions")
    ratio = config["local_support"]["frequency_ratio"]
    nodes = protocol["validation_frequency_ratios"]
    if (
        ratio <= 1
        or len(set(nodes)) != len(nodes)
        or any(not 1 / ratio < x < ratio or x == 1 for x in nodes)
    ):
        raise ValueError("invalid frequency support or validation nodes")
    physics = config["physics"]
    if (
        physics["storage_coefficient"] <= 0
        or physics["pumping"]["rate_m3s"] <= 0
        or physics["transmissivity"]["reference_m2s"] <= 0
        or physics["transmissivity"]["variance"] <= 0
        or physics["transmissivity"]["corr_len_m"] <= 0
        or any(
            side != {"type": "dirichlet", "value": 0.0} for side in physics["boundaries"].values()
        )
        or physics["regional_domain"]["outer_dirichlet_perturbation_head"] != 0
    ):
        raise ValueError("invalid hydraulic units or boundary contract")
    if (
        physics["observations"]["selected_network"]
        not in physics["observations"]["candidate_networks"]
    ):
        raise ValueError("undeclared receiver network")
    if any(config["splits"][name] < 1 for name in ("train_max", "val", "dev")):
        raise ValueError("TRAIN, VAL and DEV must be nonempty")
    if (
        not 0
        < protocol["inverse_panel_count"]
        <= config["splits"]["dev"] - protocol["optimizer_development_count"]
    ):
        raise ValueError("invalid inversion panel bounds")
    if any(
        config["training"][key] <= 0
        for key in ("epochs", "batch_size", "learning_rate", "gradient_clip_norm")
    ):
        raise ValueError("invalid training settings")
    if any(
        config["inversion"][key] <= 0
        for key in ("adam_learning_rate", "lbfgs_learning_rate", "stopping_window")
    ):
        raise ValueError("invalid MAP settings")
    return config


def validate_design_identity(design_id, protocol):
    if declaration_digest(design_id) != protocol["design_identity_sha256"]:
        raise ValueError("artifact differs from the frozen physical design identity")


def bind_design_identity(config, design_id):
    """Resolve the private artifact identity against the published declaration."""
    if not config["runtime"].get("synthetic_fixture"):
        validate_design_identity(design_id, config["protocol"])
    if config.get("physical_design_id", design_id) != design_id:
        raise ValueError("configuration and artifact design identities disagree")
    return {**config, "physical_design_id": design_id}


def validate_inverse_route(
    config, frozen, record_identity, condition, tones, frequency_design_id=None
):
    scope = mainline_dev_scope(config, frozen["formal_dev_scope"]["field_ids"])
    if record_identity["field_id"] not in scope["inverse_field_ids"]:
        raise ValueError("record is outside the frozen inversion panel")
    if {"condition": condition, "tones": list(tones)} not in scope["inverse_routes"]:
        raise ValueError("condition and tone subset are outside the frozen inversion routes")
    if record_identity["design_id"] != config["physical_design_id"] or record_identity[
        "implementation_only"
    ] is not bool(config["runtime"].get("synthetic_fixture")):
        raise ValueError("record does not have the formal physical design identity")
    if (
        frequency_design_id is not None
        and record_identity["frequency_design_id"] != frequency_design_id
    ):
        raise ValueError("record and surrogate frequency design identities disagree")
