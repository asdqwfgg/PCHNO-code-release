"""Read measured record members and validate their identity."""

import numpy as np

from .data import commanded_pumping, endpoint_excluded_time_grid
from .physics import observation_wells
from .protocol import ordered_frequencies


def _compact_covariance(value):
    value = np.asarray(value, np.float64)
    if (
        value.ndim == 2
        and value.shape[0] == value.shape[1]
        and np.count_nonzero(value) == len(value)
        and np.all(np.diag(value) > 0)
    ):
        return np.diag(value).copy()
    return value


def visible_record(path, condition, config, *, field_ids, observation_statistics):
    """Read a measured record, never load the hidden execution or field members here."""
    conditions = config["protocol"]["joint_conditions"]
    if condition not in conditions:
        raise ValueError("unregistered record condition")
    prefix = condition + "_"
    contract = config["record_contract"]
    with np.load(path, allow_pickle=False) as row:
        field_id = row["field_id"].item()
        if (
            type(field_id) is not int
            or field_id not in field_ids
            or str(row["scene_id"]) != config["physics"]["scene_id"]
            or str(row["dataset_type"]) != "protocol_record"
            or str(row["protocol_id"]) != "P3"
            or str(row["time_semantics"]) != contract["time_semantics"]
            or str(row["observation_model"]) != contract["observation_model"]
            or (
                "defect_version" in row and str(row["defect_version"]) != contract["defect_version"]
            )
            or type(row["time_grid_samples"].item()) is not int
            or row["time_grid_samples"].item() != config["time"]["selected_fastest_period_samples"]
        ):
            raise ValueError("record field/scene/protocol identity mismatch")
        keys = (
            "timestamps_s",
            "q_obs_m3s",
            "q_cmd_m3s",
            "h_obs_m",
            "pump_mask",
            "head_mask",
            "omega_command_rad_s",
            "head_reference_m",
            "dt_nominal_s",
            "Sigma_q",
            "Sigma_h",
        )
        record = {key: np.asarray(row[prefix + key]) for key in keys}
        components = row[prefix + "measurement_seed_components"]
        expected = [
            config["runtime"]["seed"],
            field_id,
            contract["p3_seed_index"],
            conditions.index(condition),
            0,
            1,
        ]
        if components.dtype.kind not in "iu" or not np.array_equal(components, expected):
            raise ValueError("record generation identity differs from the requested condition")
        if (
            observation_statistics["split"] != "train"
            or observation_statistics["test_accessed"] is not False
            or str(row[prefix + "observation_covariance_provenance"])
            != observation_statistics["provenance"]
            or float(record["head_reference_m"]) != float(observation_statistics["h_ref_m"])
        ):
            raise ValueError("record head scale differs from the frozen TRAIN-only declaration")
        wells = np.asarray([(w.x, w.y) for w in observation_wells(config)])
        locations = row["observation_locations_m"]
        if (
            locations.shape != wells.shape
            or not np.allclose(locations, wells, rtol=1e-12, atol=1e-12)
            or record["h_obs_m"].ndim != 2
            or record["h_obs_m"].shape[0] != len(wells)
        ):
            raise ValueError("record receiver geometry differs from the frozen scene")
        defect = config["defects"][condition]
        h_ref = float(record["head_reference_m"])
        amplitude = config["physics"]["pumping"]["rate_m3s"]
        for member, value in {
            "realized_head_noise_sd_m": defect["head_noise_fraction"] * h_ref,
            "realized_pump_noise_sd_m3s": defect["pump_noise_fraction"] * amplitude,
            "drift_end_to_end_m": defect["drift_end_to_end_fraction"] * h_ref,
        }.items():
            if not np.isclose(float(row[prefix + member]), value, rtol=1e-12, atol=0):
                raise ValueError("record perturbation metadata differs from its condition")
        identity = {
            key: np.asarray(row[key]).item()
            for key in (
                "field_id",
                "scene_id",
                "design_id",
                "frequency_design_id",
                "implementation_only",
            )
        }
    record["Sigma_q"] = _compact_covariance(record["Sigma_q"])
    record["Sigma_h"] = _compact_covariance(record["Sigma_h"])
    identity["condition"] = condition
    record = normalized_visible_record(record)
    validate_measured_record(record, config)
    nominal = endpoint_excluded_time_grid(
        record["omega_command_rad_s"],
        config["time"]["selected_analysis_cycles"],
        config["time"]["selected_fastest_period_samples"],
    )
    timestamps = record["timestamps_s"]
    if not np.allclose(timestamps[[0, -1]], nominal[[0, -1]], rtol=1e-12, atol=1e-12):
        raise ValueError("record jitter changes the fixed window endpoints")
    unjittered = np.allclose(timestamps, nominal, rtol=1e-12, atol=1e-12)
    if unjittered != (defect["timestamp_jitter_dt"] == 0):
        raise ValueError("timestamps disagree with the declared jitter condition")
    pump_mask, head_mask = record["pump_mask"], record["head_mask"]
    if pump_mask.sum() < 11 or np.any(head_mask.sum(axis=1) < 8):
        raise ValueError("record masks leave too few samples for three harmonics and the trend")
    if defect["random_missing_fraction"] == defect["gap_low_periods"] == 0 and (
        not pump_mask.all() or not head_mask.all()
    ):
        raise ValueError("record masks disagree with the declared missingness condition")
    if condition == "C0" and not np.allclose(
        record["q_obs_m3s"], record["q_cmd_m3s"], rtol=1e-12, atol=1e-15
    ):
        raise ValueError("nominal condition does not match the commanded pump")
    return record, identity


def normalized_visible_record(record):
    """Canonicalize only unused observations; commands, times and masks remain binding."""
    result = {key: np.asarray(value).copy() for key, value in record.items()}
    time = result["timestamps_s"]
    q = result["q_obs_m3s"]
    head = result["h_obs_m"]
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("invalid visible timestamps")
    if (
        q.shape != time.shape
        or result["q_cmd_m3s"].shape != time.shape
        or head.ndim != 2
        or head.shape[1] != len(time)
    ):
        raise ValueError("visible record axes mismatch")
    for value_key, mask_key in (("q_obs_m3s", "pump_mask"), ("h_obs_m", "head_mask")):
        value = result[value_key]
        mask = result[mask_key]
        if mask.shape != value.shape or not np.isin(mask, [False, True]).all():
            raise ValueError("invalid visible observation mask")
        mask = mask.astype(bool)
        if not np.isfinite(value[mask]).all():
            raise ValueError("nonfinite visible observation")
        result[mask_key] = mask
        result[value_key] = np.where(mask, value, 0.0)
    for key, value in result.items():
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite visible record member: {key}")
    return result


def validate_measured_record(record, config):
    """Check the three-tone signed command and declared measurement variances."""
    protocol = config["protocol"]
    time = record["timestamps_s"]
    omega = record["omega_command_rad_s"]
    rate = config["physics"]["pumping"]["rate_m3s"]
    if not np.array_equal(omega, ordered_frequencies(config)):
        raise ValueError("record command frequencies differ from the frozen protocol")
    for key in ("head_reference_m", "dt_nominal_s"):
        value = np.asarray(record[key])
        if value.ndim or not np.isfinite(value) or value <= 0:
            raise ValueError(f"record {key} must be a finite positive scalar")
    sampling = config["time"]
    nominal = endpoint_excluded_time_grid(
        omega, sampling["selected_analysis_cycles"], sampling["selected_fastest_period_samples"]
    )
    if len(time) != len(nominal) or not np.isclose(
        record["dt_nominal_s"], nominal[1], rtol=1e-12, atol=0
    ):
        raise ValueError("record sampling differs from the frozen time window")
    if not np.allclose(
        record["q_cmd_m3s"], commanded_pumping(time, omega, rate), rtol=1e-12, atol=1e-15
    ):
        raise ValueError("record command history differs from the signed pumping protocol")
    variances = {
        "Sigma_q": (protocol["declared_pump_noise_fraction"] * rate) ** 2,
        "Sigma_h": (protocol["declared_head_noise_fraction"] * float(record["head_reference_m"]))
        ** 2,
    }
    for name, variance in variances.items():
        if (
            record[name].shape != time.shape
            or variance <= 0
            or not np.allclose(record[name], variance, rtol=1e-12, atol=0)
        ):
            raise ValueError(f"record {name} differs from the frozen measurement model")
