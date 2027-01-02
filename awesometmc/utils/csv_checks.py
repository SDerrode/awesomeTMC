"""Check shared by every reader of a data file (learning, filters, GUI)."""

from __future__ import annotations

import numpy as np

__all__ = ["step_problem"]


def step_problem(n) -> str | None:
    """Say where the time index ``n`` does not go up by 1, or None if it always does.

    The models link each row to the next one: shuffled rows or a missing step give wrong
    estimates and wrong filtered values.
    """
    n = np.asarray(n, dtype=float)
    bad = np.flatnonzero(~(np.diff(n) == 1))
    if bad.size == 0:
        return None
    i = int(bad[0])
    return (
        f"column n must go up by 1 from one row to the next, but {n[i]:.10g} is followed by "
        f"{n[i + 1]:.10g} (data rows {i + 1} and {i + 2}; {bad.size} such place(s))"
    )
