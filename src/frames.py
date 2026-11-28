"""The result format shared by every algorithm.

One format means one map player can animate all algorithms, and one table can
compare them. Algorithms return ``RouteResult(...).to_dict()``.
"""
import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


def _to_builtin(value: Any) -> Any:
    """Convert a NumPy value to plain Python. Called by json for unknown types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} cannot be written to JSON")


@dataclass
class RouteResult:
    """What one algorithm found, and how it got there."""

    algorithm: str
    best_route: list[str]  # names in visiting order, including the start
    best_cost_km: float
    evaluations: int  # each algorithm must document what it counts
    runtime_ms: float  # for quantum algorithms: time to SIMULATE the circuit
    frames: list[dict[str, Any]] = field(default_factory=list)  # animation steps, in order

    def to_dict(self) -> dict[str, Any]:
        """Return the shared result dict."""
        return asdict(self)

    def to_json(self) -> str:
        """Return strict JSON, so a browser's JSON.parse always accepts it.

        Python's json would otherwise write NaN and Infinity, which are not
        valid JSON. Those raise ValueError here instead.
        """
        return json.dumps(
            self.to_dict(), default=_to_builtin, allow_nan=False, ensure_ascii=False
        )
