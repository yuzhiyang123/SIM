"""
Run the requested experiment:
- Pick one best configuration for each method (ue / ue_proj / bs / bs_proj).
- Run N random seeds (default 50) for each method.
- Each run uses fixed iteration steps (default 10).
- Export step-sumrate curve (mean/std over seeds), total 4 method curves.

How best config is selected:
1) Read `results/analysis/best_by_method_scenario.csv` (or user-provided CSV).
2) If --layers and --dt-over-lambda are specified, pick that scenario row per method.
3) Otherwise, pick global-best row per method by highest final_rate_mean.

Outputs:
- raw per-seed per-step CSV
- summary (mean/std) per-method per-step CSV
- optional PNG plot (if matplotlib is available)
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import sys
from statistics import mean, pstdev
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from iter_old import iter_BS_ZF, iter_UE_ZF
from setup import StackSurfaceConfig
from SIM_basis import StackedSurface

METHODS = {
    "ue": (iter_UE_ZF, False),
    "ue_proj": (iter_UE_ZF, True),
    "bs": (iter_BS_ZF, False),
    "bs_proj": (iter_BS_ZF, True),
}

ALGO_KEYS = [
    "ratio_target",
    "ratio_smooth",
    "lr_scale",
    "lr_p_phi_ratio",
    "alpha_base",
    "alpha_target_back",
    "alpha_exp",
    "penalty_init",
]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _to_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def read_csv_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select_best_configs(rows: List[dict], layers: int | None, dt_over_lambda: float | None) -> Dict[str, dict]:
    """
    Return one selected best config row per method.
    """
    out: Dict[str, dict] = {}
    for m in METHODS.keys():
        candidates = [r for r in rows if r.get("method") == m]
        if layers is not None:
            candidates = [r for r in candidates if int(float(r.get("layers", 0))) == int(layers)]
        if dt_over_lambda is not None:
            candidates = [
                r for r in candidates
                if abs(float(r.get("dt_over_lambda", -1)) - float(dt_over_lambda)) < 1e-12
            ]
        if not candidates:
            raise RuntimeError(f"No best config found for method={m} under filters layers={layers}, dt={dt_over_lambda}")

        candidates = sorted(candidates, key=lambda r: _to_float(r.get("final_rate_mean", 0.0)), reverse=True)
        out[m] = candidates[0]
    return out


def build_params(base_cfg: StackSurfaceConfig, best_row: dict) -> dict:
    params = asdict(base_cfg)
    params["optimizer"] = dict(params["optimizer"])

    # Scenario params from selected best row
    layers = int(float(best_row["layers"]))
    dtl = float(best_row["dt_over_lambda"])
    params["layers"] = layers
    params["D_t"] = dtl * float(params["light_lambda"])
    params["d"] = float(params["D_t"]) / float(params["layers"])

    # LR scaling
    lr_scale = float(best_row["lr_scale"])
    ratio = max(float(best_row["lr_p_phi_ratio"]), 1e-8)
    ratio_sqrt = np.sqrt(ratio)
    params["optimizer"]["lr_P"] *= lr_scale * ratio_sqrt
    params["optimizer"]["lr_phi"] *= lr_scale / ratio_sqrt
    return params


def run_one_seed(method: str, best_row: dict, seed: int, n_steps: int, base_sigma: float, base_sigma_back: float) -> List[float]:
    cfg = StackSurfaceConfig()
    cfg.sigma = base_sigma
    cfg.sigma_back = base_sigma_back

    params_dict = build_params(cfg, best_row)
    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    iter_func, use_proj = METHODS[method]

    ratio_target = float(best_row["ratio_target"])
    ratio_smooth = float(best_row["ratio_smooth"])
    alpha_base = float(best_row["alpha_base"])
    alpha_target_back = float(best_row["alpha_target_back"])
    alpha_exp = float(best_row["alpha_exp"])
    penalty_weight = float(best_row["penalty_init"])
    alpha = alpha_base

    rates = []
    for _ in range(n_steps):
        P_grad, phi_grads, rate, _, _, _, stats = iter_func(
            sim,
            penalty_weight=penalty_weight,
            UE_max_power=cfg.UE_max_power,
            UE_alpha=alpha,
            calc_grad_proj=use_proj,
            debug=False,
            return_stats=True,
        )
        sim.optimizer_step(P_grad, phi_grads)

        rate_mean = float(rate.mean().item())
        rates.append(rate_mean)

        main_e = max(float(stats["main_grad_energy"]), 1e-12)
        pen_unscaled_e = max(float(stats["penalty_grad_unscaled_energy"]), 1e-12)
        back_e = max(float(stats["backward_grad_energy"]), 1e-12)

        penalty_desired = np.sqrt(ratio_target * main_e / pen_unscaled_e)
        penalty_weight = (1 - ratio_smooth) * penalty_weight + ratio_smooth * penalty_desired
        penalty_weight = clamp(float(penalty_weight), 1e-4, 1e4)

        alpha = alpha_base * (alpha_target_back / back_e) ** alpha_exp
        alpha = clamp(float(alpha), 1e-4, 10.0)

    return rates


def write_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def maybe_plot(summary_rows: List[dict], out_png: Path):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warn] matplotlib unavailable, skip plot: {e}")
        return

    method_order = ["ue", "ue_proj", "bs", "bs_proj"]
    colors = {
        "ue": "tab:blue",
        "ue_proj": "tab:cyan",
        "bs": "tab:orange",
        "bs_proj": "tab:red",
    }

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for m in method_order:
        sub = [r for r in summary_rows if r["method"] == m]
        if not sub:
            continue
        sub = sorted(sub, key=lambda r: int(r["step"]))
        x = [int(r["step"]) for r in sub]
        y = [float(r["rate_mean"]) for r in sub]
        s = [float(r["rate_std"]) for r in sub]
        ax.plot(x, y, marker="o", linewidth=1.8, label=m, color=colors.get(m))
        ax.fill_between(x, [a - b for a, b in zip(y, s)], [a + b for a, b in zip(y, s)], alpha=0.18,
                        color=colors.get(m))

    ax.set_title("Step-SumRate Curves (Best config per method)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Sum-rate")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Run 4-method step-sumrate curve with best configs")
    p.add_argument("--best-csv", type=str, default="results/analysis/best_by_method_scenario.csv",
                   help="CSV from analyze_sweep_results")
    p.add_argument("--layers", type=int, default=None,
                   help="Optional: force scenario layers for all methods")
    p.add_argument("--dt-over-lambda", type=float, default=None,
                   help="Optional: force scenario dt_over_lambda for all methods")
    p.add_argument("--num-seeds", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=42)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--sigma-back", type=float, default=0.0)
    p.add_argument("--out-dir", type=str, default="results/best4_step_curve")
    args = p.parse_args()

    best_rows = read_csv_rows(Path(args.best_csv))
    chosen = select_best_configs(best_rows, args.layers, args.dt_over_lambda)

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    raw_rows = []

    for method in ["ue", "ue_proj", "bs", "bs_proj"]:
        br = chosen[method]
        print(f"[info] method={method} selected layers={br['layers']} dt={br['dt_over_lambda']} final_mean={br['final_rate_mean']}")
        for seed in seeds:
            rates = run_one_seed(method, br, seed, args.steps, args.sigma, args.sigma_back)
            for i, r in enumerate(rates, start=1):
                row = {
                    "method": method,
                    "seed": seed,
                    "step": i,
                    "rate": r,
                    "layers": int(float(br["layers"])),
                    "dt_over_lambda": float(br["dt_over_lambda"]),
                }
                for k in ALGO_KEYS:
                    row[k] = float(br[k])
                raw_rows.append(row)

    # aggregate
    summary_rows = []
    for method in ["ue", "ue_proj", "bs", "bs_proj"]:
        for step in range(1, args.steps + 1):
            vals = [r["rate"] for r in raw_rows if r["method"] == method and r["step"] == step]
            summary_rows.append({
                "method": method,
                "step": step,
                "count": len(vals),
                "rate_mean": mean(vals) if vals else 0.0,
                "rate_std": pstdev(vals) if len(vals) > 1 else 0.0,
            })

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "step_curve_raw.csv", raw_rows)
    write_csv(out_dir / "step_curve_summary.csv", summary_rows)

    # save chosen configs for reproducibility
    chosen_rows = []
    for m in ["ue", "ue_proj", "bs", "bs_proj"]:
        r = dict(chosen[m])
        r["method"] = m
        chosen_rows.append(r)
    write_csv(out_dir / "chosen_best_configs.csv", chosen_rows)

    maybe_plot(summary_rows, out_dir / "step_curve_4methods.png")

    print(f"Done. Raw/summary written to: {out_dir}")


if __name__ == "__main__":
    main()
