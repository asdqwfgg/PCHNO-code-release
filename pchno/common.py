"""Deterministic state and atomic checkpoint writes."""

import hashlib
import json
from pathlib import Path
from time import sleep
from typing import Any


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def deterministic_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Small shared state writer; callers never expose a half-written resume record."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # ponytail: <=1.55 s for transient Windows file-sharing denial; persistent permission errors still fail.
    for attempt in range(6):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.05 * 2**attempt)


def atomic_torch_save(torch, value: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(target)


def rng_state(torch, numpy_rng) -> dict[str, Any]:
    import random

    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": numpy_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(torch, numpy_rng, state: dict[str, Any]) -> None:
    import random

    random.setstate(state["python_rng_state"])
    numpy_rng.bit_generator.state = state["numpy_rng_state"]
    torch.set_rng_state(state["torch_rng_state"].cpu())
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_state"]])
