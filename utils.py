import numpy as np
import math
from dataclasses import dataclass, field
from typing import Dict, List, Any
import pandas as pd
import torch

@dataclass
class Writer:
    max_iter: int
    verbose: bool = False
    _last_iter_id: int = field(default=-1, init=False)
    _exp: int = field(default=0, init=False)
    _stats: Dict[str, List[Dict[str, float]]] = field(default_factory=dict, init=False)

    def _ensure_key(self, key: str):
        if key not in self._stats:
            self._stats[key] = [{"n": 0.0, "sum": 0.0, "M2": 0.0} for _ in range(self.max_iter)]

    def _update_welford(self, cell: Dict[str, float], x: float):
        cell["n"] += 1.0
        cell["sum"] += x
        cell["M2"] += x * x

    def register(self, *, iter_id: int, **kwargs: Any):
        if self.verbose:
            ks = ", ".join(f"{k}={v}" for k, v in kwargs.items())
            print(f"[writer] exp={self._exp} iter={iter_id} | {ks}")
        if self._last_iter_id >= 0 and iter_id < self._last_iter_id:
            self._exp += 1
        self._last_iter_id = iter_id
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.sum().item()
            self._ensure_key(k)
            self._update_welford(self._stats[k][iter_id], float(v))

    def to_dataframe(self) -> pd.DataFrame:
        rows = []
        for k, series in self._stats.items():
            for it, cell in enumerate(series):
                n = int(cell["n"])
                if n == 0:
                    continue
                mean = cell["sum"] / n
                var = cell["M2"] - (cell["sum"] * mean)
                var = var / (n-1)
                std = math.sqrt(var)
                rows.append({
                    "metric": k,
                    "iter_id": it,
                    "count": n,
                    "mean": mean,
                    "variance": var,
                    "std": std,
                })
        return pd.DataFrame(rows).sort_values(["metric", "iter_id"]).reset_index(drop=True)

    def to_csv(self, path: str, index: bool = False):
        self.to_dataframe().to_csv(path, index=index)


def get_path_loss(M, d_r_low, d_r_high, high, C_0, alpha, D_t, light_lambda, np_gen):
    """
    generate path loss vector in different way
    :param M: the number of users
    :param d_r_low: min distance of distribution of users
    :param d_r_high: max distance of distribution of users
    :param high: the high of BS
    :param C_0:
    :param alpha:
    :param D_t: the thickness of SIM
    :param light_lambda: wave length of light
    :return: path loss vector
    """
    # test
    # a = np.array([100, 150, 125, 200])
    # user_d = np.sqrt(np.square(a) + np.square(high - D_t))
    # simulation 1
    user_d = np.sqrt(np.square(np_gen.uniform(d_r_low, d_r_high, M)) + np.square(high - D_t))
    pl = 10 ** (C_0/10) * (user_d ** -alpha)
    # simulation 2
    # users = np.arange(1, M + 1)
    # location = 10 * users
    # user_d = np.sqrt(np.square(location) + np.square(location) + np.square(high - D_t))
    # pl = np.square(light_lambda/(4*np.pi)) / (user_d ** alpha)
    return pl
