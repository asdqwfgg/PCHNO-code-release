"""Stdlib-only resource setup, imported before numerical libraries by CLI entrypoints."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path


class StopRequested(KeyboardInterrupt):
    """A user cancellation at a committed task boundary."""


class StopRequest:
    def __init__(self):
        self.reason = None
        self.previous = {}

    def request(self, signum):
        import signal

        self.reason = signal.Signals(signum).name if isinstance(signum, int) else str(signum)

    def check(self):
        if self.reason is not None:
            raise StopRequested(f"{self.reason or 'CANCEL'} requested at a safe boundary")

    def __enter__(self):
        import signal
        import threading

        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
                if signum is not None:
                    self.previous[signum] = signal.getsignal(signum)
                    try:
                        signal.signal(signum, lambda received, frame: self.request(received))
                    except (OSError, ValueError):
                        self.previous.pop(signum)
                        if signum == signal.SIGINT:
                            for installed, old in self.previous.items():
                                signal.signal(installed, old)
                            self.previous.clear()
                            raise
        return self

    def __exit__(self, kind, error, trace):
        import signal

        for signum, previous in self.previous.items():
            signal.signal(signum, previous)


def bootstrap_threads():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--numeric-threads", type=int, default=int(os.environ.get("PCHNO_NUMERIC_THREADS", "1"))
    )
    args, _ = parser.parse_known_args()
    if os.environ.get("PCHNO_SPAWN_WORKER") == "1":
        args.numeric_threads = 1
    if args.numeric_threads < 1:
        raise ValueError("numeric-threads must be positive")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(args.numeric_threads)
    os.environ["OMP_MAX_ACTIVE_LEVELS"] = "1"
    return args.numeric_threads


@contextmanager
def exclusive_output(directory):
    """Hold one writer lock while committing run artifacts."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".writer.lock"
    with lock.open("x", encoding="ascii") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()
