"""Fixed-reference MAP with transactional Adam and L-BFGS steps."""

import copy
from pathlib import Path

import numpy as np
import torch

from .common import atomic_torch_save

MAP_HISTORY_COLUMNS = (
    "total",
    "data",
    "prior",
    "normalized_gradient",
    "step_norm",
    "alpha_norm",
    "relative_objective_change",
    "function_evaluations",
    "gradient_evaluations",
)


def optimize_whitened(
    initial,
    objective,
    *,
    adam_steps,
    lbfgs_steps,
    adam_learning_rate,
    lbfgs_learning_rate,
    normalized_gradient_tolerance,
    relative_objective_tolerance,
    stopping_window,
    checkpoint_path=None,
    checkpoint_identity=None,
    resume=False,
    max_evaluations=None,
    interrupt_after=None,
    stop_request=None,
):
    """Commit outer steps only. A trial line-search step cannot enter a checkpoint."""
    if (
        initial.ndim != 1
        or not initial.numel()
        or not torch.is_floating_point(initial)
        or not torch.isfinite(initial).all()
    ):
        raise ValueError("MAP initial coefficients must be a finite nonempty floating vector")
    if any(type(n) is not int or n < 0 for n in (adam_steps, lbfgs_steps)) or (
        max_evaluations is not None and (type(max_evaluations) is not int or max_evaluations < 1)
    ):
        raise ValueError("invalid MAP budget")

    if (
        type(stopping_window) is not int
        or stopping_window < 1
        or any(not np.isfinite(x) or x <= 0 for x in (adam_learning_rate, lbfgs_learning_rate))
        or any(
            not np.isfinite(x) or x < 0
            for x in (normalized_gradient_tolerance, relative_objective_tolerance)
        )
    ):
        raise ValueError("invalid MAP optimizer contract")
    contract = (
        adam_steps,
        lbfgs_steps,
        max_evaluations,
        adam_learning_rate,
        lbfgs_learning_rate,
        normalized_gradient_tolerance,
        relative_objective_tolerance,
        stopping_window,
    )

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if resume and checkpoint is None:
        raise ValueError("resume requires a MAP checkpoint")
    if not resume and checkpoint is not None and checkpoint.exists():
        raise FileExistsError(checkpoint)
    alpha = initial.detach().clone().requires_grad_(True)
    adam = torch.optim.Adam([alpha], lr=adam_learning_rate)
    lbfgs = torch.optim.LBFGS(
        [alpha], lr=lbfgs_learning_rate, max_iter=1, line_search_fn="strong_wolfe"
    )
    history = []
    best = alpha.detach().clone()
    best_loss, best_record = float("inf"), None
    next_adam = next_lbfgs = functions = gradients = 0
    reason = "RUNNING"

    if resume:
        state = torch.load(checkpoint, map_location=alpha.device, weights_only=False)
        if (
            state.get("schema") != "PCHNO_MAP_V1"
            or state.get("identity") != checkpoint_identity
            or state.get("contract") != contract
            or state["alpha"].shape != initial.shape
        ):
            raise ValueError("MAP resume identity/optimizer mismatch")
        if state["reason"] == "FAILED":
            raise ValueError("FAILED MAP checkpoint requires diagnosis")
        alpha.detach().copy_(state["alpha"])
        adam.load_state_dict(state["adam"])
        lbfgs.load_state_dict(state["lbfgs"])
        best, history, reason = state["best"], state["history"], state["reason"]
        next_adam, next_lbfgs = state["steps"]
        functions, gradients = state["evaluations"]
        if history:
            best_record = min(history, key=lambda row: row[2])
            best_loss = best_record[2]
        if reason == "INTERRUPTED":
            reason = "RUNNING"

    class EvaluationBudget(Exception):
        """A control stop, not a numerical failure."""

    def evaluate():
        nonlocal functions, gradients
        if stop_request:
            stop_request.check()
        if max_evaluations is not None and functions >= max_evaluations:
            raise EvaluationBudget()
        functions += 1
        data = objective(alpha)
        if stop_request:
            stop_request.check()
        if isinstance(data, tuple):
            value, gradient = data
            value = torch.as_tensor(value, device=alpha.device, dtype=torch.float64)
            gradient = torch.as_tensor(gradient, device=alpha.device, dtype=alpha.dtype)
            if (
                value.ndim
                or gradient.shape != alpha.shape
                or not torch.isfinite(value)
                or not torch.isfinite(gradient).all()
            ):
                raise ValueError("invalid data value/gradient callback")
            data = value.detach() + torch.sum((alpha - alpha.detach()) * gradient.detach())
        if data.ndim or not torch.isfinite(data):
            raise ValueError("NONFINITE_MAP_OBJECTIVE")
        prior = 0.5 * alpha.double().square().sum()
        total = data + prior
        total.backward()
        gradients += 1
        if alpha.grad is None or not torch.isfinite(alpha.grad).all():
            raise ValueError("NONFINITE_MAP_GRADIENT")
        return total, data, prior

    def record(before, stage):
        nonlocal best, best_loss, best_record, reason
        adam.zero_grad()
        lbfgs.zero_grad()
        total, data, prior = evaluate()
        value = float(total.detach())
        gradient = float(torch.linalg.norm(alpha.grad) / max(alpha.numel(), 1) ** 0.5)
        if stop_request:
            stop_request.check()
        relative = (
            float("inf")
            if not history
            else abs(value - history[-1][2]) / max(abs(history[-1][2]), 1e-12)
        )
        row = (
            len(history),
            stage,
            value,
            float(data.detach()),
            float(prior.detach()),
            gradient,
            float(torch.linalg.norm(alpha.detach() - before)),
            float(torch.linalg.norm(alpha.detach())),
            relative,
            functions,
            gradients,
        )
        history.append(row)
        if value < best_loss:
            best_loss = value
            best = alpha.detach().clone()
            best_record = row
        if len(history) >= stopping_window:
            tail = history[-stopping_window:]
            if all(
                r[5] <= normalized_gradient_tolerance and r[8] <= relative_objective_tolerance
                for r in tail
            ):
                reason = "CONVERGED"
            elif all(r[1] == "LBFGS" and r[6] == 0.0 and r[8] == 0.0 for r in tail):
                reason = "NUMERICAL_STAGNATION"

    def save():
        if checkpoint is not None:
            atomic_torch_save(
                torch,
                {
                    "schema": "PCHNO_MAP_V1",
                    "identity": checkpoint_identity,
                    "contract": contract,
                    "alpha": alpha.detach(),
                    "best": best,
                    "history": history,
                    "reason": reason,
                    "adam": adam.state_dict(),
                    "lbfgs": lbfgs.state_dict(),
                    "steps": (next_adam, next_lbfgs),
                    "evaluations": (functions, gradients),
                },
                checkpoint,
            )

    if not history:
        try:
            record(alpha.detach().clone(), "INITIAL")
        except BaseException as error:
            reason = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            save()
            raise
        save()

    committed = 0
    while reason == "RUNNING" and (next_adam < adam_steps or next_lbfgs < lbfgs_steps):
        stage = "ADAM" if next_adam < adam_steps else "LBFGS"
        active = adam if stage == "ADAM" else lbfgs
        before = alpha.detach().clone()
        state_before = copy.deepcopy(active.state_dict())

        def closure():
            active.zero_grad()
            return evaluate()[0]

        try:
            if stage == "ADAM":
                closure()
                adam.step()
            else:
                lbfgs.step(closure)
            record(before, stage)
        except BaseException as error:
            alpha.detach().copy_(before)
            active.load_state_dict(state_before)
            reason = (
                "EVALUATION_BUDGET"
                if isinstance(error, EvaluationBudget)
                else "INTERRUPTED"
                if isinstance(error, KeyboardInterrupt)
                else "FAILED"
            )
            save()
            if not isinstance(error, EvaluationBudget):
                raise
            break
        next_adam += int(stage == "ADAM")
        next_lbfgs += int(stage == "LBFGS")
        committed += 1
        if reason == "RUNNING" and next_adam == adam_steps and next_lbfgs == lbfgs_steps:
            reason = "BUDGET_LIMIT"
        if (
            interrupt_after is not None
            and committed >= interrupt_after
            and reason not in ("CONVERGED", "NUMERICAL_STAGNATION")
        ):
            reason = "INTERRUPTED"
            save()
            raise KeyboardInterrupt("controlled interruption after committed outer step")
        save()
    if reason == "RUNNING":
        reason = "BUDGET_LIMIT"
        save()
    return {
        "alpha": best,
        "current_alpha": alpha.detach().clone(),
        "best_record": best_record,
        "best_objective": best_loss,
        "objective_history": np.asarray([row[2:] for row in history], float),
        "objective_history_columns": MAP_HISTORY_COLUMNS,
        "objective_history_stages": [row[1] for row in history],
        "stopping_reason": reason,
        "converged": reason == "CONVERGED",
        "function_evaluations": functions,
        "gradient_evaluations": gradients,
        "next_adam": next_adam,
        "next_lbfgs": next_lbfgs,
    }


def reference_map_terms(model, basis, front, config, locations, *, tones=(0, 1, 2)):
    """Fixed-R* transfer-residual data term shared by every formal MAP entry.

    Returns the frozen-KL reconstruction and the whitened residual objective
    ``0.5*||L^-1 (G_obs - G_pred)||^2``, where ``L`` is the Cholesky factor of the
    frozen residual covariance R*.  Both the observed and the predicted quantity
    are unit-flow complex responses at the estimated frequencies and the same
    wells.  ``optimize_whitened`` adds the standard-normal KL prior
    ``0.5*||alpha||^2`` once, so callers must not add it again.
    """
    from .protocol import MAINLINE_METHOD, MAINLINE_LIKELIHOOD

    if config.get("method") != MAINLINE_METHOD or config.get("likelihood") != MAINLINE_LIKELIHOOD:
        raise ValueError("joint MAP requires registered method")
    if front.get("status") != "VALID_INTERIOR":
        raise ValueError("invalid observed protocol")
    fixed = front["fixed_reference"]
    observed, factor, indices = fixed.subset(np.asarray(tones))
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    vectors = torch.as_tensor(np.array(basis.vectors, copy=True), device=device, dtype=dtype)
    eigenvalues = torch.as_tensor(
        np.array(basis.eigenvalues, copy=True), device=device, dtype=dtype
    )
    domain = config["physics"]["domain"]
    if (
        vectors.shape != (domain["nx"] * domain["ny"], basis.rank)
        or tuple(basis.metadata["shape"]) != (domain["ny"], domain["nx"])
        or not np.isfinite(basis.mean)
        or not torch.isfinite(vectors).all()
        or eigenvalues.shape != (basis.rank,)
        or not torch.isfinite(eigenvalues).all()
        or torch.any(eigenvalues <= 0)
    ):
        raise ValueError("invalid fixed KL coordinates")
    omega = torch.as_tensor(front["pump_estimate"].omegas_rad_s, device=device, dtype=dtype)
    target = torch.as_tensor(observed.copy(), device=device, dtype=torch.float64)
    chol = torch.as_tensor(factor.copy(), device=device, dtype=torch.float64)
    scales = torch.sqrt(eigenvalues)
    locations = torch.as_tensor(locations, device=device, dtype=dtype)

    def reconstruct(alpha):
        return (basis.mean + vectors @ (scales * alpha)).reshape(1, 1, *basis.metadata["shape"])

    def objective(alpha):
        predicted = model.pack_wells(reconstruct(alpha), omega, locations, tones=tones)[0].double()
        residual = (target - predicted)[:, None]
        white = torch.linalg.solve_triangular(chol, residual, upper=False)
        return 0.5 * white.square().sum()

    return {
        "fixed": fixed,
        "indices": indices,
        "omega": omega,
        "target": target,
        "reconstruct": reconstruct,
        "objective": objective,
    }


def joint_reference_map(
    model,
    basis,
    front,
    config,
    locations,
    *,
    tones=(0, 1, 2),
    optimizer=None,
    checkpoint_path=None,
    resume=False,
    model_identity=None,
    observation_identity=None,
    basis_identity=None,
    stop_request=None,
):
    terms = reference_map_terms(model, basis, front, config, locations, tones=tones)
    parameter = next(model.parameters())
    options = {**config["inversion"], **(optimizer or {})}
    result = optimize_whitened(
        parameter.new_zeros(basis.rank),
        terms["objective"],
        **options,
        checkpoint_path=checkpoint_path,
        resume=resume,
        stop_request=stop_request,
        checkpoint_identity={
            "model": model_identity,
            "observation": observation_identity,
            "basis": basis_identity,
            "tones": list(tones),
        },
    )
    with torch.no_grad():
        field = terms["reconstruct"](result["alpha"])
        result["estimated_Y"] = field.cpu().numpy()[0, 0]
        result["predicted_transfer"] = (
            model.predict_wells(field, terms["omega"], locations).cpu().numpy()[0]
        )
    return result
