"""
Run the requested experiment:
- Pick one configuration for each method (ue / ue_proj / bs / bs_proj).
- Run N random seeds (default 50) for each method.
- Each run uses fixed iteration steps (default 10).
- Export step-sumrate curve (mean/std over seeds), total 4 method curves.

Config source (priority):
1) --manual-config-json : user-specified config file (recommended when you want full manual control)
2) --best-csv (+ optional --layers/--dt-over-lambda): auto-pick from analysis CSV

Outputs:
- raw per-seed per-step CSV
- summary (mean/std) per-method per-step CSV
- chosen config snapshot CSV
- optional PNG plot (if matplotlib is available)
"""

from __future__ import annotations

import argparse
import csv
import json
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

SCENARIO_KEYS = ["layers", "dt_over_lambda"]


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


def write_csv(path: Path, rows: List[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def manual_config_template() -> dict:
    """Template JSON structure for fully manual config control."""
    return {
        "ue": {
            "layers": 5,
            "dt_over_lambda": 10.0,
            "ratio_target": 1.0,
            "ratio_smooth": 0.5,
            "lr_scale": 1.0,
            "lr_p_phi_ratio": 0.25,
            "alpha_base": 0.1,
            "alpha_target_back": 0.001,
            "alpha_exp": 0.2,
            "penalty_init": 5.0,
        },
        "ue_proj": {
            "layers": 5,
            "dt_over_lambda": 10.0,
            "ratio_target": 0.2,
            "ratio_smooth": 0.2,
            "lr_scale": 1.0,
            "lr_p_phi_ratio": 0.36,
            "alpha_base": 0.1,
            "alpha_target_back": 0.0001,
            "alpha_exp": 0.2,
            "penalty_init": 5.0,
        },
        "bs": {
            "layers": 5,
            "dt_over_lambda": 10.0,
            "ratio_target": 1.0,
            "ratio_smooth": 0.5,
            "lr_scale": 3.0,
            "lr_p_phi_ratio": 0.25,
            "alpha_base": 0.03,
            "alpha_target_back": 0.001,
            "alpha_exp": 0.5,
            "penalty_init": 10.0,
        },
        "bs_proj": {
            "layers": 5,
            "dt_over_lambda": 10.0,
            "ratio_target": 1.0,
            "ratio_smooth": 0.5,
            "lr_scale": 2.0,
            "lr_p_phi_ratio": 0.16,
            "alpha_base": 0.03,
            "alpha_target_back": 0.01,
            "alpha_exp": 0.5,
            "penalty_init": 20.0,
        },
    }


def validate_manual_config(cfg: dict):
    required = SCENARIO_KEYS + ALGO_KEYS
    for m in METHODS.keys():
        if m not in cfg:
            raise ValueError(f"manual config missing method key: {m}")
        for k in required:
            if k not in cfg[m]:
                raise ValueError(f"manual config missing key {k} for method={m}")


def select_best_configs(rows: List[dict], layers: int | None, dt_over_lambda: float | None) -> Dict[str, dict]:
    """Return one selected best config row per method from analysis CSV."""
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


def load_chosen_configs(args) -> Dict[str, dict]:
    """
    Load chosen per-method configs from either manual JSON or auto-best CSV.
    Returns a dict with methods as keys and config dicts as values.
    """
    if args.manual_config_json:
        manual_path = Path(args.manual_config_json)
        cfg = json.loads(manual_path.read_text(encoding="utf-8"))
        validate_manual_config(cfg)
        # normalize numeric types
        out = {}
        for m, row in cfg.items():
            nr = {k: float(v) if k in (SCENARIO_KEYS + ALGO_KEYS) else v for k, v in row.items()}
            nr["method"] = m
            nr["final_rate_mean"] = nr.get("final_rate_mean", -1.0)
            out[m] = nr
        return out

    best_rows = read_csv_rows(Path(args.best_csv))
    return select_best_configs(best_rows, args.layers, args.dt_over_lambda)


def build_params(base_cfg: StackSurfaceConfig, chosen_row: dict) -> dict:
    params = asdict(base_cfg)
    params["optimizer"] = dict(params["optimizer"])

    # scenario params from selected row
    layers = int(float(chosen_row["layers"]))
    dtl = float(chosen_row["dt_over_lambda"])
    params["layers"] = layers
    params["D_t"] = dtl * float(params["light_lambda"])
    params["d"] = float(params["D_t"]) / float(params["layers"])

    # learning-rate scaling
    lr_scale = float(chosen_row["lr_scale"])
    ratio = max(float(chosen_row["lr_p_phi_ratio"]), 1e-8)
    ratio_sqrt = np.sqrt(ratio)
    params["optimizer"]["lr_P"] *= lr_scale * ratio_sqrt
    params["optimizer"]["lr_phi"] *= lr_scale / ratio_sqrt
    return params


def run_one_seed(method: str, chosen_row: dict, seed: int, n_steps: int, base_sigma: float, base_sigma_back: float) -> List[float]:
    cfg = StackSurfaceConfig()
    cfg.sigma = base_sigma
    cfg.sigma_back = base_sigma_back

    params_dict = build_params(cfg, chosen_row)
    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    iter_func, use_proj = METHODS[method]

    ratio_target = float(chosen_row["ratio_target"])
    ratio_smooth = float(chosen_row["ratio_smooth"])
    alpha_base = float(chosen_row["alpha_base"])
    alpha_target_back = float(chosen_row["alpha_target_back"])
    alpha_exp = float(chosen_row["alpha_exp"])
    penalty_weight = float(chosen_row["penalty_init"])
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

    ax.set_title("Step-SumRate Curves (4 methods)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Sum-rate")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Run 4-method step-sumrate curve")

    # auto-pick mode
    p.add_argument("--best-csv", type=str, default="results/analysis/best_by_method_scenario.csv",
                   help="CSV from analyze_sweep_results (used when --manual-config-json is NOT provided)")
    p.add_argument("--layers", type=int, default=None,
                   help="Optional: force scenario layers for auto-pick mode")
    p.add_argument("--dt-over-lambda", type=float, default=None,
                   help="Optional: force scenario dt_over_lambda for auto-pick mode")

    # manual mode
    p.add_argument("--manual-config-json", type=str, default="",
                   help="Manual config JSON path. If set, it overrides auto-pick mode.")
    p.add_argument("--dump-config-template", type=str, default="",
                   help="Write a manual-config template JSON to this path and exit.")

    # run controls
    p.add_argument("--num-seeds", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=42)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--sigma-back", type=float, default=0.0)
    p.add_argument("--out-dir", type=str, default="results/best4_step_curve")
    args = p.parse_args()

    if args.dump_config_template:
        out_path = Path(args.dump_config_template)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manual_config_template(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Template written to: {out_path}")
        return

    chosen = load_chosen_configs(args)

    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    raw_rows = []

    for method in ["ue", "ue_proj", "bs", "bs_proj"]:
        br = chosen[method]
        print(f"[info] method={method} selected layers={br['layers']} dt={br['dt_over_lambda']}")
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
