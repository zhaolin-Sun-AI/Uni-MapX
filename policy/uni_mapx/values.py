"""Value types shared by the robot controller and its isolated Python notebook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np


class ClearanceMM(float):
    """Minimum clearance in mm that also unpacks / indexes as `(min_mm, link_a, link_b)`.

    Clearance queries are consumed both as a scalar (`clr >= 10.0`, `f"{clr:.1f}"`) and as a
    `(distance, closest_link_a, closest_link_b)` triple; this value supports both call styles.
    """

    def __new__(cls, min_mm: float, link_a: str = "", link_b: str = ""):
        obj = super().__new__(cls, float(min_mm))
        obj.link_a = str(link_a)
        obj.link_b = str(link_b)
        return obj

    def _as_tuple(self) -> Tuple[float, str, str]:
        return (float(self), self.link_a, self.link_b)

    def __iter__(self):
        return iter(self._as_tuple())

    def __len__(self) -> int:
        return 3

    def __getitem__(self, idx):
        return self._as_tuple()[idx]

    def __repr__(self) -> str:
        return f"ClearanceMM({float(self):.2f}, {self.link_a!r}, {self.link_b!r})"


@dataclass
class IKSolution:
    q: np.ndarray
    pos_err_mm: float
    ori_err_deg: float
    table_clear_mm: float


class SolutionSet(dict):
    """Solver result dict that also behaves like the list of its `solutions`.

    `len(res)`, `res[0]`, `res[:3]` and `for sol in res` address the ranked solutions, while string keys
    (`res["ok"]`, `res.get("best")`, `res.items()`) keep the plain dict behaviour.
    """

    def _sols(self) -> List[Any]:
        sols = dict.get(self, "solutions")
        return list(sols) if isinstance(sols, (list, tuple)) else []

    def __len__(self) -> int:
        return len(self._sols())

    def __bool__(self) -> bool:
        return True

    def __iter__(self):
        return iter(self._sols())

    def __getitem__(self, key):
        if isinstance(key, (int, slice, np.integer)):
            return self._sols()[key]
        return dict.__getitem__(self, key)
