"""Random seed helpers for repeatable local runs.

Note: exact numerical determinism is not guaranteed across different hardware,
operating systems, or library versions (especially for PyTorch kernels).
"""

from __future__ import annotations

import importlib
import random

from speechsense.exceptions import ConfigurationError


def set_global_seed(seed: int) -> dict[str, bool]:
    """Seed Python's RNG and any installed numeric/ML backends.

    NumPy and PyTorch are imported opportunistically so core foundation checks
    do not require heavy libraries to be installed.

    Returns a mapping indicating which backends were seeded.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigurationError(f"seed must be a non-negative integer, got: {seed!r}")

    random.seed(seed)
    seeded: dict[str, bool] = {"python_random": True, "numpy": False, "torch": False}

    try:
        numpy = importlib.import_module("numpy")
    except ImportError:
        numpy = None
    if numpy is not None:
        numpy.random.seed(seed)
        seeded["numpy"] = True

    try:
        torch = importlib.import_module("torch")
    except ImportError:
        torch = None
    if torch is not None:
        torch.manual_seed(seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded["torch"] = True

    return seeded
