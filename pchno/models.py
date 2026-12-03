"""Fourier layers and three independent frequency-conditioned surrogates."""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as functional


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        scale = 1 / max(in_channels * out_channels, 1)
        shape = (in_channels, out_channels, modes_y, modes_x, 2)
        self.positive = nn.Parameter(scale * torch.randn(shape))
        self.negative = nn.Parameter(scale * torch.randn(shape))

    @staticmethod
    def _multiply(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", values, torch.view_as_complex(weights))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, ny, nx = values.shape
        fourier = torch.fft.rfft2(values)
        result = torch.zeros(
            (batch, self.out_channels, ny, nx // 2 + 1), device=values.device, dtype=fourier.dtype
        )
        my = min(self.modes_y, ny // 2)
        mx = min(self.modes_x, nx // 2 + 1)
        result[:, :, :my, :mx] = self._multiply(
            fourier[:, :, :my, :mx], self.positive[:, :, :my, :mx]
        )
        result[:, :, -my:, :mx] = self._multiply(
            fourier[:, :, -my:, :mx], self.negative[:, :, :my, :mx]
        )
        return torch.fft.irfft2(result, s=(ny, nx))


class FNOBlock(nn.Module):
    """Spectral plus local 1x1 paths; there is deliberately no residual skip."""

    def __init__(self, width: int, modes_x: int, modes_y: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes_x, modes_y)
        self.local = nn.Conv2d(width, width, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.spectral(values) + self.local(values)


class FourierBackbone(nn.Module):
    """Guo layout: padding, four operator blocks, last block linear, pointwise projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        width: int,
        depth: int,
        modes_x: int,
        modes_y: int,
        projection_width: int,
        padding_y: tuple[float, float],
        padding_x: tuple[float, float],
    ) -> None:
        super().__init__()
        padding_y, padding_x = tuple(map(float, padding_y)), tuple(map(float, padding_x))
        if (
            min(in_channels, out_channels, width, depth, modes_x, modes_y, projection_width) <= 0
            or len(padding_y) != 2
            or len(padding_x) != 2
            or min(*padding_y, *padding_x) < 0
        ):
            raise ValueError("invalid Fourier-backbone dimensions")
        self.padding_y, self.padding_x = padding_y, padding_x
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.ModuleList(FNOBlock(width, modes_x, modes_y) for _ in range(depth))
        self.project = nn.Sequential(
            nn.Conv2d(width, projection_width, 1),
            nn.GELU(),
            nn.Conv2d(projection_width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 1),
        )

    def forward(self, channels: torch.Tensor) -> torch.Tensor:
        values = self.lift(channels)
        ny, nx = values.shape[-2:]
        top, bottom = (round(ny * ratio) for ratio in self.padding_y)
        left, right = (round(nx * ratio) for ratio in self.padding_x)
        if left or right or top or bottom:
            values = functional.pad(values, (left, right, top, bottom))
        for index, block in enumerate(self.blocks):
            values = block(values)
            if index + 1 < len(self.blocks):
                values = functional.gelu(values)
        if left or right or top or bottom:
            values = values[..., top : top + ny, left : left + nx]
        return self.project(values)


def _coordinates(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, ny, nx = reference.shape
    x = (torch.arange(nx, device=reference.device, dtype=reference.dtype) + 0.5) / nx
    y = (torch.arange(ny, device=reference.device, dtype=reference.dtype) + 0.5) / ny
    return x.view(1, 1, 1, nx).expand(batch, 1, ny, nx), y.view(1, 1, ny, 1).expand(
        batch, 1, ny, nx
    )


class FrequencyConditionedFNO(nn.Module):
    """(standardized lnT,x/L,y/L,log omega,z) -> full [Re G,Im G]."""

    def __init__(
        self,
        *,
        width: int,
        depth: int,
        modes_x: int,
        modes_y: int,
        projection_width: int,
        padding_y: tuple[float, float],
        padding_x: tuple[float, float],
        ln_t_mean: float,
        ln_t_std: float,
        omega_reference: float,
        log_omega_std: float,
        domain_length: float,
        diffusivity_reference: float,
    ) -> None:
        super().__init__()
        self.core = FourierBackbone(
            5,
            2,
            width=width,
            depth=depth,
            modes_x=modes_x,
            modes_y=modes_y,
            projection_width=projection_width,
            padding_y=padding_y,
            padding_x=padding_x,
        )
        for name, value in {
            "ln_t_mean": ln_t_mean,
            "ln_t_std": ln_t_std,
            "omega_reference": omega_reference,
            "log_omega_std": log_omega_std,
            "domain_length": domain_length,
            "diffusivity_reference": diffusivity_reference,
        }.items():
            self.register_buffer(name, torch.tensor(float(value)))

    def channels(self, ln_t: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        if ln_t.ndim != 4 or ln_t.shape[1] != 1:
            raise ValueError("lnT must be [B,1,Y,X]")
        batch = ln_t.shape[0]
        omega = torch.as_tensor(omega, device=ln_t.device, dtype=ln_t.dtype)
        if omega.ndim == 0:
            omega = omega.expand(batch)
        elif omega.ndim == 1 and omega.shape == (batch,):
            pass
        else:
            raise ValueError(
                "FrequencyConditionedFNO accepts only one shared scalar tone or [B]; use PCHNO.predict_transfer for explicit [K] or [B,K] tones"
            )
        if torch.any(omega <= 0):
            raise ValueError("omega must be positive")
        xx, yy = _coordinates(ln_t)
        standardized = (ln_t - self.ln_t_mean) / self.ln_t_std.clamp_min(1e-12)
        log_omega = (
            (
                torch.log(omega / self.omega_reference.clamp_min(1e-12))
                / self.log_omega_std.clamp_min(1e-12)
            )
            .view(batch, 1, 1, 1)
            .expand_as(xx)
        )
        radius = torch.sqrt((xx - 0.5).square() + (yy - 0.5).square()) * self.domain_length
        z = radius * torch.sqrt(omega.view(batch, 1, 1, 1) / self.diffusivity_reference)
        return torch.cat((standardized, xx, yy, log_omega, z), 1)

    def raw_response(self, ln_t: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        """Cell-centre values are unconstrained; PDE boundaries lie on domain faces."""
        return self.core(self.channels(ln_t, omega))

    def forward(self, ln_t: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
        return self.raw_response(ln_t, omega)


class ThreeChannelFNO(nn.Module):
    """Independent existing FNOs in one model, with one common input field."""

    names = ("low", "mid", "high")

    def __init__(
        self,
        support,
        normalizations,
        architecture,
        *,
        domain_length,
        diffusivity_reference,
    ):
        super().__init__()
        from .protocol import MAINLINE_METHOD

        if (
            support.get("method") != MAINLINE_METHOD
            or len(support["centers_rad_s"]) != 3
            or set(normalizations) != set(self.names)
        ):
            raise ValueError("three-channel identity is incomplete")
        self.support = support
        self.normalizations = normalizations
        self.architecture = architecture
        self.channels = nn.ModuleDict(
            {
                name: FrequencyConditionedFNO(
                    **architecture,
                    ln_t_mean=normalizations[name]["ln_t_mean"],
                    ln_t_std=normalizations[name]["ln_t_std"],
                    omega_reference=support["centers_rad_s"][i],
                    log_omega_std=1.0,
                    domain_length=domain_length,
                    diffusivity_reference=diffusivity_reference,
                )
                for i, name in enumerate(self.names)
            }
        )

    def predict_transfer(self, field, omegas, *, tones=(0, 1, 2)):
        tones = tuple(tones)
        if (
            not tones
            or len(set(tones)) != len(tones)
            or any(
                not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i not in (0, 1, 2)
                for i in tones
            )
        ):
            raise ValueError("invalid three-channel tone subset")
        omega = torch.as_tensor(omegas, device=field.device, dtype=field.dtype)
        if omega.ndim == 1:
            omega = omega[None].expand(field.shape[0], -1)
        if (
            omega.shape != (field.shape[0], 3)
            or not torch.isfinite(omega).all()
            or torch.any(omega <= 0)
        ):
            raise ValueError("three-channel frequencies must be [3] or [B,3]")
        centers = omega.new_tensor(self.support["centers_rad_s"])
        delta = torch.log(omega / centers)
        tolerance = 8 * torch.finfo(omega.dtype).eps
        if torch.any(delta < self.support["train_delta"][0] - tolerance) or torch.any(
            delta > self.support["train_delta"][-1] + tolerance
        ):
            raise ValueError("frequency outside registered local support")
        return torch.stack([self.channels[self.names[i]](field, omega[:, i]) for i in tones], 1)

    def predict_wells(self, field, omegas, locations, *, tones=(0, 1, 2)):
        values = self.predict_transfer(field, omegas, tones=tones)
        locations = torch.as_tensor(locations, device=field.device, dtype=field.dtype)
        return torch.stack(
            [sample_observations(values[:, i], locations) for i in range(values.shape[1])], 2
        )

    def pack_wells(self, field, omegas, locations, *, tones=(0, 1, 2)):
        return self.predict_wells(field, omegas, locations, tones=tones).reshape(field.shape[0], -1)

    def forward(self, field, omegas):
        return self.predict_transfer(field, omegas)


def _within_one_ulp(stored, rebuilt) -> bool:
    """True when every stored node equals its rebuilt value to within one float64 ULP.

    The frozen checkpoints store the channel nodes as ``centre*exp(train_delta)``.
    Rebuilding that product can differ from the stored number in the last bit when
    the platform's ``exp`` rounds differently, so an exact equality test is not
    portable.  This accepts only the immediate neighbours of the rebuilt value and
    rejects anything further away.
    """
    stored = np.asarray(stored, float)
    rebuilt = np.asarray(rebuilt, float)
    if (
        stored.shape != rebuilt.shape
        or not np.isfinite(stored).all()
        or not np.isfinite(rebuilt).all()
    ):
        return False
    return bool(
        np.all(
            (stored == rebuilt)
            | (stored == np.nextafter(rebuilt, np.inf))
            | (stored == np.nextafter(rebuilt, -np.inf))
        )
    )


def checkpoint_description(root, *, bounded=False):
    """Describe three selected checkpoints without copying their metadata."""
    from pathlib import Path
    from .common import file_sha256

    root = Path(root)
    relative = {
        name: f"{name}/{'latest.pt' if bounded else 'best.pt'}" for name in ThreeChannelFNO.names
    }
    if not all((root / name).is_file() for name in relative.values()):
        return None
    identities = [
        torch.load(root / path, map_location="cpu", weights_only=True)["run_identity"]["identity"]
        for path in relative.values()
    ]
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("selected checkpoints disagree on the model identity")
    return {
        "format": "THREE_INDEPENDENT_FNO_V2",
        "identity": identities[0],
        "channels": relative,
        "checkpoint_sha256": {name: file_sha256(root / path) for name, path in relative.items()},
    }


def _load_channels(description, root, config, device, *, formal):
    import hashlib
    from pathlib import Path
    from .protocol import (
        MAINLINE_METHOD,
        canonical_splits,
        mainline_support,
        ordered_frequencies,
        project_contract,
    )

    names = ThreeChannelFNO.names
    if description.get("format") != "THREE_INDEPENDENT_FNO_V2" or set(
        description["channels"]
    ) != set(names):
        raise ValueError("not a three-channel model descriptor")
    digests = description.get("checkpoint_sha256")
    if (
        not isinstance(digests, dict)
        or set(digests) != set(names)
        or len(set(digests.values())) != len(names)
    ):
        raise ValueError("checkpoint SHA256 declaration must cover three independent channels")
    identity = description["identity"]
    support = identity["support"]
    if (
        support["method"] != MAINLINE_METHOD
        or identity["scene_id"] != config["physics"]["scene_id"]
    ):
        raise ValueError("model descriptor method/selection mismatch")
    fixture = bool(config["runtime"].get("synthetic_fixture"))
    if formal:
        splits = canonical_splits(config)
        centers = ordered_frequencies(config)
        domain = {
            "frequency_design_id": support["physical_frequency_design_id"],
            "PROTOCOLS": {
                "P3": centers,
                **{label: [value] for label, value in zip(("P1-L", "P1-M", "P1-H"), centers)},
            },
        }
        if (
            identity.get("physical_design_id") != config["physical_design_id"]
            or support != mainline_support(config, domain)
            or not set(identity["selection"]["selected_field_ids"]) <= set(splits["train"])
            or not identity["selection"]["selected_field_ids"]
        ):
            raise ValueError("checkpoint design, TRAIN identity or frequency support differs")
    else:
        splits = None

    root = Path(root).resolve()
    payloads, norms = {}, {}
    architecture = None
    for index, name in enumerate(names):
        path = (root / description["channels"][name].replace(chr(92), "/")).resolve()
        if not path.is_relative_to(root):
            raise ValueError("checkpoint path escapes the declared weight root")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digests[name]:
                raise ValueError(f"{name} checkpoint contents differ from the model descriptor")
            handle.seek(0)
            item = torch.load(handle, map_location="cpu", weights_only=True)
        run = item["run_identity"]
        if architecture is None:
            architecture = run["architecture"]
        if (
            run["identity"] != identity
            or run["channel"] != index
            or run["task"] != "frequency"
            or run["architecture"] != architecture
            or project_contract(run["physical_config"], config["physics"]) != config["physics"]
        ):
            raise ValueError("channel identity/architecture mismatch")
        norm = item["normalization"]
        expected = np.asarray(support["centers_rad_s"][index]) * np.exp(support["train_delta"])
        if (
            not _within_one_ulp(norm["scale_omegas"], expected)
            or not np.isfinite([norm["ln_t_mean"], norm["ln_t_std"]]).all()
            or norm["ln_t_std"] <= 0
        ):
            raise ValueError("channel normalization/node mismatch")
        if formal and (
            architecture != config["model"]["fno"]
            or item.get("status") != ("BOUNDED_CHECK_ONLY" if fixture else "TRAINED")
            or item.get("implementation_only") is not fixture
            or item.get("updates", 0) < 1
            or item.get("epoch", 0) < 1
            or not np.isfinite(item.get("best_metric", float("nan")))
            or norm.get("provenance") != "SELECTED_TRAIN_ONLY"
            or not run.get("val_field_ids")
            or not set(run["val_field_ids"]) <= set(splits["val"])
        ):
            raise ValueError(
                "formal model requires TRAIN normalization and VAL-selected checkpoints"
            )
        payloads[name], norms[name] = item["model"], norm

    physics = config["physics"]
    model = ThreeChannelFNO(
        support,
        norms,
        architecture,
        domain_length=physics["domain"]["length_x"],
        diffusivity_reference=physics["transmissivity"]["reference_m2s"]
        / physics["storage_coefficient"],
    )
    for i, (name, channel) in enumerate(model.channels.items()):
        weights = payloads[name]
        if any(not torch.isfinite(tensor).all() for tensor in weights.values()):
            raise ValueError(f"{name} checkpoint contains nonfinite parameters")
        channel.load_state_dict(weights)
        norm = norms[name]
        if (
            not np.isclose(
                float(channel.omega_reference), support["centers_rad_s"][i], rtol=2e-7, atol=0
            )
            or float(channel.log_omega_std) != 1.0
            or not np.isclose(
                float(channel.domain_length), physics["domain"]["length_x"], rtol=2e-7, atol=0
            )
            or not np.isclose(
                float(channel.diffusivity_reference),
                physics["transmissivity"]["reference_m2s"] / physics["storage_coefficient"],
                rtol=2e-7,
                atol=0,
            )
            or not np.isclose(float(channel.ln_t_mean), norm["ln_t_mean"], rtol=2e-7, atol=1e-12)
            or not np.isclose(float(channel.ln_t_std), norm["ln_t_std"], rtol=2e-7, atol=0)
        ):
            raise ValueError("checkpoint anchor/normalization buffers disagree")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.float().to(device).eval()


def dev_validation_contract(description, config, dev_ids):
    from .protocol import declaration_digest

    support = description["identity"]["support"]
    return {
        "split": "DEV",
        "implementation_only": bool(config["runtime"].get("implementation_only")),
        "split_sha256": declaration_digest(list(dev_ids)),
        "field_count": len(dev_ids),
        "aggregation": "per-field mean of relative L2 over the declared local nodes",
        "thresholds": config["training"]["adequacy"],
        "model_identity_sha256": declaration_digest(description["identity"]),
        "channels": {
            name: {
                "channel": name,
                "checkpoint_sha256": description["checkpoint_sha256"][name],
                "omegas_rad_s": [
                    float(support["centers_rad_s"][i] * np.exp(delta))
                    for delta in support["val_delta"]
                ],
            }
            for i, name in enumerate(ThreeChannelFNO.names)
        },
    }


def dev_channel_passes(metrics, thresholds):
    return metrics.keys() == thresholds.keys() and all(
        np.isfinite(metrics[key]) and 0 <= metrics[key] <= limit
        for key, limit in thresholds.items()
    )


def summarize_dev_rows(rows, dev_ids, omegas):
    expected = [(field_id, omega) for field_id in dev_ids for omega in omegas]
    actual = [(row["field_id"], row["omega_rad_s"]) for row in rows]
    if actual != expected or not expected:
        raise ValueError("DEV evidence must include every field and frequency node in order")
    values = np.asarray([[row["full_field_relative_l2"], row["well_relative_l2"]] for row in rows])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("invalid DEV node errors")
    error = values.reshape(-1, len(omegas), 2).mean(axis=1)
    return {
        "median_full_field_unseen": float(np.median(error[:, 0])),
        "median_well_unseen": float(np.median(error[:, 1])),
        "q95_well_unseen": float(np.quantile(error[:, 1], 0.95)),
    }


def dev_artifact_paths(root, *, bounded):
    prefix = "bounded_" if bounded else ""
    return (
        root / ("bounded_admitted_model.json" if bounded else "model.json"),
        root / f"{prefix}dev_validation.json",
    )


def load_three_channel_model(description_path, config, device, *, formal=False, channel_root=None):
    import hashlib
    import json
    from pathlib import Path
    import re

    from .protocol import canonical_splits, declaration_digest

    path = Path(description_path)
    description = json.loads(path.read_text(encoding="utf-8"))
    if formal:
        if set(description.get("checkpoint_sha256", {})) != set(ThreeChannelFNO.names):
            raise ValueError("formal checkpoints require three SHA256 declarations")
        _, receipt_path = dev_artifact_paths(
            path.parent,
            bounded=bool(config["runtime"].get("synthetic_fixture")),
        )
        if not receipt_path.is_file():
            raise ValueError("model requires its bound DEV validation record")
        contents = receipt_path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != description.get("dev_validation_sha256"):
            raise ValueError("model requires its bound DEV validation record")
        receipt = json.loads(contents)
        dev_ids = canonical_splits(config)["dev"]
        expected = dev_validation_contract(description, config, dev_ids)
        channels = receipt.get("channels", {})
        if (
            any(receipt.get(k) != v for k, v in expected.items() if k != "channels")
            or channels.keys() != expected["channels"].keys()
        ):
            raise ValueError("DEV validation scope, thresholds or model identity mismatch")
        manifest = receipt.get("dataset_manifest")
        if not isinstance(manifest, dict) or declaration_digest(manifest) != receipt.get(
            "dataset_manifest_sha256"
        ):
            raise ValueError("invalid DEV dataset manifest")
        headers, labels = manifest.get("header_sha256", []), manifest.get("labels", [])
        if not headers or not labels:
            raise ValueError("DEV manifest has no input evidence")
        names = set()
        for item in labels:
            index, field_id = item["dataset"], item["field_id"]
            if type(index) is not int or not 0 <= index < len(headers) or field_id not in dev_ids:
                raise ValueError("DEV label is outside the declared split or dataset")
            names.add((index, field_id))
        if len(names) != len(labels) or any(
            not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha)
            for sha in [*headers, *(entry["sha256"] for entry in labels)]
        ):
            raise ValueError("invalid DEV input content identity")
        used_labels = set()
        for name, member in expected["channels"].items():
            result = channels[name]
            metrics = result.get("metrics", {})
            if (
                any(result.get(k) != v for k, v in member.items())
                or result.get("status") != "PASS"
                or not dev_channel_passes(metrics, expected["thresholds"])
            ):
                raise ValueError(f"{name} DEV validation did not pass")
            rows = result["rows"]
            calculated = summarize_dev_rows(rows, dev_ids, member["omegas_rad_s"])
            if calculated != metrics:
                raise ValueError(f"{name} DEV summary does not match its node errors")
            used_labels.update((row["dataset"], row["field_id"]) for row in rows)
        if used_labels != names:
            raise ValueError("DEV candidate labels differ from the dataset manifest")
    return _load_channels(
        description, channel_root or path.parent, config, device, formal=formal
    ), description


def sample_observations(field: torch.Tensor, locations_xy_normalized: torch.Tensor) -> torch.Tensor:
    """Bilinear cell-centre sampling consistent with physical coordinates x/L,y/L."""
    if locations_xy_normalized.ndim == 2:
        locations_xy_normalized = locations_xy_normalized.expand(field.shape[0], -1, -1)
    locations = locations_xy_normalized.to(field)
    batch, channels, ny, nx = field.shape
    fx = locations[..., 0] * nx - 0.5
    fy = locations[..., 1] * ny - 0.5
    x0 = fx.floor().long().clamp(0, nx - 1)
    x1 = (x0 + 1).clamp(0, nx - 1)
    y0 = fy.floor().long().clamp(0, ny - 1)
    y1 = (y0 + 1).clamp(0, ny - 1)
    wx = (fx - x0).clamp(0, 1)
    wy = (fy - y0).clamp(0, 1)
    values = field.permute(0, 2, 3, 1)
    indices = torch.arange(batch, device=field.device)[:, None]
    return (
        values[indices, y0, x0] * (1 - wx)[..., None] * (1 - wy)[..., None]
        + values[indices, y0, x1] * wx[..., None] * (1 - wy)[..., None]
        + values[indices, y1, x0] * (1 - wx)[..., None] * wy[..., None]
        + values[indices, y1, x1] * wx[..., None] * wy[..., None]
    )
