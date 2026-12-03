"""Independent channel training and held-out DEV acceptance."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from .common import (
    atomic_torch_save,
    atomic_write_json,
    deterministic_seed,
    file_sha256,
    restore_rng_state,
    rng_state,
)
from .data import (
    MainlineLabels,
    FrequencyLabelDataset,
    EpochFieldSampler,
    collate_frequency,
    StreamingMoments,
    source_cell_loss_mask,
)
from .models import (
    FrequencyConditionedFNO,
    ThreeChannelFNO,
    checkpoint_description,
    _load_channels,
    dev_channel_passes,
    dev_validation_contract,
    sample_observations,
)
from .physics import grid_from_config, observation_wells, p3_well, source_support_cells
from .protocol import (
    bind_design_identity,
    load_config,
    mainline_identity,
    project_contract,
    validate_splits,
)
from .resources import StopRequest, exclusive_output


def task_normalization(dataset, mask, stop_request=None):
    if dataset.store.split != "train":
        raise ValueError("normalization requires TRAIN labels")
    fields = StreamingMoments()
    for field_id in dataset.store.field_ids:
        if stop_request:
            stop_request.check()
        fields.add(dataset.store.field(field_id))
    result = {"ln_t_mean": fields.mean, "ln_t_std": fields.std, "provenance": "SELECTED_TRAIN_ONLY"}
    full = np.zeros(dataset.per_field)
    well = full.copy()
    counts = full.copy()
    for index in range(len(dataset)):
        if stop_request:
            stop_request.check()
        row = dataset[index]
        slot = index % dataset.per_field
        full[slot] += np.mean(np.abs(row["target"][mask]) ** 2)
        well[slot] += np.mean(np.abs(row["wells"]) ** 2)
        counts[slot] += 1
    result.update(
        scale_omegas=dataset.omegas,
        complex_field_scale=np.sqrt(full / counts).tolist(),
        complex_well_scale=np.sqrt(well / counts).tolist(),
    )
    if min(*result["complex_field_scale"], *result["complex_well_scale"]) <= 0:
        raise ValueError("zero frequency scale")
    return result


def _worker_init(_):
    import torch

    torch.set_num_threads(1)


def make_task_loader(dataset, seed, workers, device, batch_size):
    import torch
    import os

    if workers:
        for key in (
            "PCHNO_SPAWN_WORKER",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "OMP_MAX_ACTIVE_LEVELS",
        ):
            os.environ[key] = "1"
    sampler = EpochFieldSampler(dataset, seed)
    generator = torch.Generator().manual_seed(seed)
    kwargs = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "generator": generator,
        "batch_size": batch_size,
        "sampler": sampler,
        "collate_fn": collate_frequency,
        "worker_init_fn": _worker_init,
    }
    if workers:
        kwargs.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context="spawn")
    return torch.utils.data.DataLoader(dataset, **kwargs), sampler


def _batch_device(batch, device):
    import torch

    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def task_loss(model, batch, norm, mask, locations, *, backward):
    from .models import sample_observations

    pred = model(batch["field"], batch["omega"])
    nodes = np.log(norm["scale_omegas"])
    query = np.log(batch["omega"].detach().cpu().double().numpy())
    tolerance = 8 * np.finfo(np.float32).eps
    if query.min() < nodes.min() - tolerance or query.max() > nodes.max() + tolerance:
        raise ValueError("loss-scale extrapolation forbidden")
    fs = pred.new_tensor(np.exp(np.interp(query, nodes, np.log(norm["complex_field_scale"]))))
    ws = pred.new_tensor(np.exp(np.interp(query, nodes, np.log(norm["complex_well_scale"]))))
    field = (pred - batch["target"])[:, :, mask].square().mean((1, 2)) / fs.square()
    well = (sample_observations(pred, locations) - batch["wells"]).square().mean(
        (1, 2)
    ) / ws.square()
    loss = (field + well).mean()
    if backward:
        loss.backward()
    return loss.detach().double()


def validate_task(model, dataset, device, stop_request=None):
    """Full ROI unsquared L2; equal conditions per field, then median across fields."""
    import torch

    errors = {field_id: [] for field_id in dataset.store.field_ids}
    model.eval()
    with torch.no_grad():
        for index in range(len(dataset)):
            if stop_request:
                stop_request.check()
            row = dataset[index]
            batch = _batch_device(collate_frequency([row]), device)
            pred = model(batch["field"], batch["omega"])
            difference = (pred - batch["target"]).double().square().sum()
            denominator = batch["target"].double().square().sum()
            if (
                not torch.isfinite(difference)
                or not torch.isfinite(denominator)
                or denominator <= 0
            ):
                raise ValueError("invalid validation record")
            errors[row["field_id"]].append(float(torch.sqrt(difference / denominator)))
    if any(len(v) != dataset.per_field for v in errors.values()):
        raise ValueError("incomplete validation field")
    return float(np.median([np.mean(v) for v in errors.values()])), errors


def train_task(
    config,
    identity,
    train_store,
    val_store,
    output,
    *,
    channel,
    device,
    epochs,
    max_updates=None,
    resume=False,
    stop_request,
):
    if (
        train_store.split != "train"
        or val_store.split != "val"
        or not train_store.field_ids
        or not val_store.field_ids
        or set(train_store.field_ids) & set(val_store.field_ids)
        or list(train_store.field_ids) != identity["selection"]["selected_field_ids"]
    ):
        raise ValueError("training requires disjoint registered TRAIN and VAL labels")
    support = identity["support"]
    train = FrequencyLabelDataset(train_store, support, channel)
    val = FrequencyLabelDataset(val_store, support, channel)
    settings = config["training"]
    architecture = config["model"]["fno"]
    device = torch.device(device)
    output.mkdir(parents=True, exist_ok=True)
    latest, best_path = output / "latest.pt", output / "best.pt"
    if not resume and (latest.exists() or best_path.exists()):
        raise FileExistsError("training output already has weights")
    grid = grid_from_config(config)
    radius = settings["source_mask_radius_cells"]
    if radius is None and config["runtime"].get("synthetic_fixture"):
        mask_np = np.ones(grid.shape, dtype=bool)
    else:
        mask_np = source_cell_loss_mask(
            grid.shape, source_support_cells(grid, p3_well(config)), radius
        )
    mask = torch.as_tensor(mask_np, device=device)
    locations = torch.tensor(
        [(w.x / grid.length_x, w.y / grid.length_y) for w in observation_wells(config)],
        device=device,
    )
    seed = deterministic_seed("MAINLINE_TRAIN", config["runtime"]["seed"], "frequency", channel)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rng = np.random.default_rng(seed)
    run_identity = {
        "identity": identity,
        "task": "frequency",
        "channel": channel,
        "architecture": architecture,
        "physical_config": config["physics"],
        "val_field_ids": list(val_store.field_ids),
        "train_declarations": train_store.declarations(),
        "val_declarations": val_store.declarations(),
        "training_seed": seed,
        "optimizer": {
            key: settings[key]
            for key in (
                "learning_rate",
                "weight_decay",
                "scheduler_factor",
                "scheduler_patience",
                "early_stopping_patience",
                "gradient_clip_norm",
            )
        },
    }
    state = torch.load(latest, map_location="cpu", weights_only=False) if resume else None
    if state and (
        state.get("schema") not in ("TRAIN_COMMITTED_V2", "PCHNO_TRAIN_V1")
        or project_contract(state["run_identity"], run_identity) != run_identity
    ):
        raise ValueError("training resume scientific identity mismatch")
    norm = (
        state["normalization"]
        if state
        else task_normalization(train, mask_np, stop_request=stop_request)
    )
    physics = config["physics"]
    model = (
        FrequencyConditionedFNO(
            **architecture,
            ln_t_mean=norm["ln_t_mean"],
            ln_t_std=norm["ln_t_std"],
            omega_reference=support["centers_rad_s"][channel],
            log_omega_std=1.0,
            domain_length=grid.length_x,
            diffusivity_reference=physics["transmissivity"]["reference_m2s"]
            / physics["storage_coefficient"],
        )
        .float()
        .to(device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=settings["scheduler_factor"], patience=settings["scheduler_patience"]
    )
    epoch = offset = updates = stale = loss_count = 0
    loss_sum, best_metric = 0.0, float("inf")
    history = []
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng_state(torch, rng, state)
        epoch, offset, updates, stale = (
            state[key] for key in ("epoch", "batch_offset", "updates", "stale")
        )
        loss_sum, loss_count = state["epoch_loss_sum"], state["epoch_loss_count"]
        best_metric = state["best_metric"] if state["best_metric"] is not None else float("inf")
        history = state["history"]
    if epoch > epochs or (epoch == epochs and offset):
        raise ValueError("resume epoch limit precedes the committed checkpoint")
    loader, sampler = make_task_loader(
        train, seed, settings["num_workers"], device, settings["batch_size"]
    )
    batches = (len(train) + loader.batch_size - 1) // loader.batch_size
    status = "BOUNDED_CHECK_ONLY" if config["runtime"].get("implementation_only") else "TRAINED"

    def save_latest(state_status, *, improved=False):
        checkpoint = {
            "schema": "PCHNO_TRAIN_V1",
            "run_identity": run_identity,
            "normalization": norm,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "batch_offset": offset,
            "updates": updates,
            "stale": stale,
            "history": history,
            "best_metric": best_metric if np.isfinite(best_metric) else None,
            "epoch_loss_sum": loss_sum,
            "epoch_loss_count": loss_count,
            "status": state_status,
            "implementation_only": status == "BOUNDED_CHECK_ONLY",
            **rng_state(torch, rng),
        }
        if improved:
            # Keep the selected state in the committed file until its best checkpoint is published.
            checkpoint["publish_best"] = True
        atomic_torch_save(torch, checkpoint, latest)
        if improved:
            publish_best(checkpoint)

    def publish_best(checkpoint):
        keys = (
            "run_identity",
            "normalization",
            "model",
            "epoch",
            "updates",
            "best_metric",
            "status",
            "implementation_only",
        )
        atomic_torch_save(torch, {key: checkpoint[key] for key in keys}, best_path)

    if state and state.get("publish_best"):
        publish_best(state)
    invocation_updates = 0
    try:
        if state is None:
            save_latest("RUNNING")
        while epoch < epochs and stale < settings["early_stopping_patience"]:
            stop_request.check()
            sampler.set_epoch(epoch, min(offset * loader.batch_size, len(train)))
            loader.generator.manual_seed(seed + epoch)
            model.train()
            take = batches - offset
            if max_updates is not None:
                take = min(take, max_updates - invocation_updates)
            if take:
                for batch in itertools.islice(loader, take):
                    stop_request.check()
                    batch = _batch_device(batch, device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = task_loss(model, batch, norm, mask, locations, backward=True)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    updates += 1
                    invocation_updates += 1
                    offset += 1
                    loss_sum += float(loss) * len(batch["field"])
                    loss_count += len(batch["field"])
            if offset < batches:
                save_latest(status)
                break
            metric, _ = validate_task(model, val, device, stop_request=stop_request)
            used_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(metric)
            history.append(
                {
                    "epoch": epoch,
                    "val_field_median_relative_l2": metric,
                    "updates": updates,
                    "train_record_mean_loss": loss_sum / loss_count,
                    "learning_rate_used": used_lr,
                    "learning_rate_next": float(optimizer.param_groups[0]["lr"]),
                }
            )
            improved = metric < best_metric
            best_metric = min(metric, best_metric)
            stale = 0 if improved else stale + 1
            epoch += 1
            offset = loss_count = 0
            loss_sum = 0.0
            save_latest(status, improved=improved)
            if invocation_updates == max_updates:
                break
    except KeyboardInterrupt:
        save_latest("INTERRUPTED")
        raise
    return {"status": status, "epoch": epoch, "updates": updates}


@torch.no_grad()
def validate_dev(config, domain, store, root, device, *, bounded=False, stop_request=None):
    """Evaluate selected checkpoints on DEV after training and VAL selection."""
    from .models import dev_artifact_paths, summarize_dev_rows
    from .protocol import canonical_splits, declaration_digest, mainline_support

    root = Path(root)
    model_path, receipt_path = dev_artifact_paths(root, bounded=bounded)
    model_path.unlink(missing_ok=True)
    receipt_path.unlink(missing_ok=True)
    if store.split != "dev" or not store.field_ids:
        raise ValueError("independent validation requires nonempty DEV labels")
    if not bounded and list(store.field_ids) != canonical_splits(config)["dev"]:
        raise ValueError("DEV acceptance requires the complete registered split")
    description = checkpoint_description(root, bounded=bounded)
    if description is None:
        raise FileNotFoundError("all three selected checkpoints are required")
    identity = description["identity"]
    if identity["support"] != mainline_support(config, domain) or set(store.field_ids) & set(
        identity["selection"]["selected_field_ids"]
    ):
        raise ValueError("DEV overlaps TRAIN or uses a different frequency design")
    model = _load_channels(description, root, config, device, formal=not bounded)
    receipt = dev_validation_contract(description, config, store.field_ids)
    thresholds = receipt["thresholds"]
    roots = list(store.header_digests)
    checked_files = {}
    manifest = {"header_sha256": list(store.header_digests.values()), "labels": []}
    grid = grid_from_config(config)
    locations = torch.tensor(
        [(w.x / grid.length_x, w.y / grid.length_y) for w in observation_wells(config)],
        device=device,
    )
    for i, name in enumerate(model.names):
        dataset = FrequencyLabelDataset(store, identity["support"], i)
        rows = []
        for j in range(len(dataset)):
            if stop_request:
                stop_request.check()
            row = dataset[j]
            field = torch.as_tensor(row["field"].copy(), device=device, dtype=torch.float32)[
                None, None
            ]
            pred = model.channels[name](field, field.new_tensor(row["omega"]))
            values = pred[0].cpu().numpy()
            wells = sample_observations(pred, locations)[0].cpu().numpy()
            targets = (row["target"], row["wells"])
            predictions = (values[0] + 1j * values[1], wells[:, 0] + 1j * wells[:, 1])
            denominators = [np.linalg.norm(target) for target in targets]
            if any(not np.isfinite(x) or x <= 0 for x in denominators):
                raise ValueError("invalid DEV reference response")
            source = row["source_path"]
            dataset_index = roots.index(source.parent)
            if source not in checked_files:
                digest = file_sha256(source)
                checked_files[source] = digest
                manifest["labels"].append(
                    {"dataset": dataset_index, "field_id": row["field_id"], "sha256": digest}
                )
            row_errors = [
                float(np.linalg.norm(prediction - target) / den)
                for prediction, target, den in zip(predictions, targets, denominators)
            ]
            rows.append(
                {
                    "dataset": dataset_index,
                    "field_id": row["field_id"],
                    "omega_rad_s": row["omega"],
                    "full_field_relative_l2": row_errors[0],
                    "well_relative_l2": row_errors[1],
                }
            )
        member = receipt["channels"][name]
        metrics = summarize_dev_rows(rows, store.field_ids, member["omegas_rad_s"])
        member.update(
            rows=rows,
            metrics=metrics,
            status="PASS" if dev_channel_passes(metrics, thresholds) else "FAIL",
        )
    if any(
        file_sha256(root / "dataset.json") != digest
        for root, digest in store.header_digests.items()
    ) or any(file_sha256(path) != digest for path, digest in checked_files.items()):
        raise ValueError("DEV inputs changed during evaluation")
    receipt.update(dataset_manifest=manifest, dataset_manifest_sha256=declaration_digest(manifest))
    atomic_write_json(receipt_path, receipt)
    if all(member["status"] == "PASS" for member in receipt["channels"].values()):
        description["dev_validation_sha256"] = file_sha256(receipt_path)
        atomic_write_json(model_path, description)
    return receipt


def training_mainline_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", help="trusted external formal configuration digest")
    for name in ("train-data", "val-data", "dev-data"):
        parser.add_argument(f"--{name}", type=Path, nargs="+")
    for name in ("splits", "frequency-domain", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--channel", choices=ThreeChannelFNO.names)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--numeric-threads", type=int, default=1)
    parser.add_argument("--bounded-smoke", action="store_true")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.dev_data and args.execute:
        from .models import dev_artifact_paths

        with exclusive_output(args.output):
            for artifact in dev_artifact_paths(args.output, bounded=args.bounded_smoke):
                artifact.unlink(missing_ok=True)
            return _run_training_command(args, parser)
    return _run_training_command(args, parser)


def _run_training_command(args, parser):
    config = load_config(
        args.config, bounded=args.bounded_smoke, expected_sha256=args.config_sha256
    )
    fixture = bool(config["runtime"].get("synthetic_fixture"))
    if args.bounded_smoke != fixture or (
        args.max_updates is not None and (not fixture or args.max_updates < 1)
    ):
        parser.error("update limits and bounded mode are available for synthetic tests only")
    if args.dev_data:
        if any((args.train_data, args.val_data, args.channel, args.resume, args.max_updates)):
            parser.error("DEV validation is separate from channel training")
    elif not all((args.train_data, args.val_data, args.channel)):
        parser.error("training requires TRAIN, VAL and one channel")
    domain = json.loads(args.frequency_domain.read_text(encoding="utf-8"))
    document = json.loads(args.splits.read_text(encoding="utf-8"))
    splits = validate_splits(config, document)
    if fixture and sum(len(splits[key]) for key in ("train", "val", "dev", "test")) > 4:
        parser.error("synthetic runs require at most four field identities")
    if args.dev_data:
        if args.execute:
            with StopRequest() as stop:
                header = json.loads((args.dev_data[0] / "dataset.json").read_text(encoding="utf-8"))
                config = bind_design_identity(config, header["design_id"])
                dev = MainlineLabels(args.dev_data, config, domain, "dev", splits["dev"])
                receipt = validate_dev(
                    config,
                    domain,
                    dev,
                    args.output,
                    args.device,
                    bounded=fixture,
                    stop_request=stop,
                )
            if any(member["status"] != "PASS" for member in receipt["channels"].values()):
                raise SystemExit("one or more DEV channels failed")
        return

    header = json.loads((args.train_data[0] / "dataset.json").read_text(encoding="utf-8"))
    config = bind_design_identity(config, header["design_id"])
    identity = mainline_identity(config, domain, document)
    train = MainlineLabels(
        args.train_data, config, domain, "train", identity["selection"]["selected_field_ids"]
    )
    val = MainlineLabels(args.val_data, config, domain, "val", splits["val"])
    if args.execute:
        with StopRequest() as stop, exclusive_output(args.output):
            outcome = train_task(
                config,
                identity,
                train,
                val,
                args.output / args.channel,
                channel=ThreeChannelFNO.names.index(args.channel),
                device=args.device,
                epochs=config["training"]["epochs"],
                resume=args.resume,
                max_updates=args.max_updates,
                stop_request=stop,
            )
            if fixture:
                description = checkpoint_description(args.output, bounded=True)
                if description:
                    atomic_write_json(args.output / "bounded_model.json", description)
        print(json.dumps(outcome))
