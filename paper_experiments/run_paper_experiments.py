"""
Run the 5 paper experiments requested by the user:

1) Comparison Among Different Methods
2) Effect of Iteration Steps
3) Effect of Background Noise Power
4) Effect of SIM Elements per Layer and Antenna Size
5) Effect of Number of SIM Layers

Design goals:
- Lots of comments for easy manual editing.
- Keep one unified runner so you can change seeds/scenarios in one place.
- Output long-format CSV files that are easy to plot in matplotlib/Origin/Excel.

Usage example:
python paper_experiments/run_paper_experiments.py \
  --seeds 42 43 44 \
  --iters 20 \
  --out-dir results/paper_experiments
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import sys

# Allow running this file directly from repo root (or any cwd).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from statistics import mean, pstdev
from typing import Dict, Iterable, List, Tuple

import numpy as np

from iter_old import iter_BS_ZF, iter_UE_ZF
from setup import StackSurfaceConfig
from SIM_basis import StackedSurface


# -----------------------------------------------------------------------------
# Method registry
# -----------------------------------------------------------------------------
METHODS = {
    "ue": (iter_UE_ZF, False),
    "ue_proj": (iter_UE_ZF, True),
    "bs": (iter_BS_ZF, False),
    "bs_proj": (iter_BS_ZF, True),
}


# -----------------------------------------------------------------------------
# Default hyper-parameters (you can edit these directly)
# -----------------------------------------------------------------------------
# These are intentionally compact and close to the high-score region observed in
# your previous sweep. You can override any subset from --method-param-json.
DEFAULT_METHOD_PARAMS: Dict[str, Dict[str, float]] = {
    "ue": {
        "ratio_target": 1.0,
        "ratio_smooth": 0.5,
        "lr_scale": 1.0,
        "lr_p_phi_ratio": 0.25,
        "alpha_base": 0.3,
        "alpha_target_back": 1e-3,
        "alpha_exp": 0.5,
        "penalty_init": 10.0,
    },
    "ue_proj": {
        "ratio_target": 1.0,
        "ratio_smooth": 0.5,
        "lr_scale": 1.0,
        "lr_p_phi_ratio": 0.25,
        "alpha_base": 0.03,
        "alpha_target_back": 1e-3,
        "alpha_exp": 0.5,
        "penalty_init": 10.0,
    },
    "bs": {
        "ratio_target": 1.0,
        "ratio_smooth": 0.5,
        "lr_scale": 2.0,
        "lr_p_phi_ratio": 0.16,
        "alpha_base": 0.03,
        "alpha_target_back": 1e-4,
        "alpha_exp": 0.5,
        "penalty_init": 20.0,
    },
    "bs_proj": {
        "ratio_target": 1.0,
        "ratio_smooth": 0.5,
        "lr_scale": 5.0,
        "lr_p_phi_ratio": 0.25,
        "alpha_base": 0.03,
        "alpha_target_back": 1e-4,
        "alpha_exp": 0.5,
        "penalty_init": 10.0,
    },
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def dbm_to_watt(dbm: float) -> float:
    """Convert dBm to Watt (power)."""
    return 10 ** (dbm / 10.0) / 1000.0


def apply_method_hparams(base_cfg: StackSurfaceConfig, hparams: Dict[str, float]) -> Dict:
    """
    Convert base dataclass config into dict and inject optimizer learning-rate scaling.

    lr_p_phi_ratio is implemented as:
      lr_P   *= lr_scale * sqrt(r)
      lr_phi *= lr_scale / sqrt(r)
    """
    params = asdict(base_cfg)
    params["optimizer"] = dict(params["optimizer"])  # defensive copy

    ratio = max(float(hparams["lr_p_phi_ratio"]), 1e-8)
    ratio_sqrt = float(np.sqrt(ratio))
    params["optimizer"]["lr_P"] *= float(hparams["lr_scale"]) * ratio_sqrt
    params["optimizer"]["lr_phi"] *= float(hparams["lr_scale"]) / ratio_sqrt
    return params


def run_single_trajectory(
    *,
    method: str,
    cfg: StackSurfaceConfig,
    hparams: Dict[str, float],
    seed: int,
    n_iter: int,
) -> Dict:
    """
    Run one (method, seed, scenario) trajectory and return full iteration stats.

    Returns:
      {
        "rates": [...],
        "best_rate": float,
        "final_rate": float,
        "history": [ {iter, rate, penalty_weight, alpha, ...}, ... ]
      }
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")

    params_dict = apply_method_hparams(cfg, hparams)
    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    iter_func, use_proj = METHODS[method]

    # Adaptive states
    penalty_weight = float(hparams["penalty_init"])
    ratio_target = float(hparams["ratio_target"])
    ratio_smooth = float(hparams["ratio_smooth"])

    alpha_base = float(hparams["alpha_base"])
    alpha_target_back = float(hparams["alpha_target_back"])
    alpha_exp = float(hparams["alpha_exp"])
    alpha = alpha_base

    rates: List[float] = []
    history: List[Dict] = []

    for i in range(n_iter):
        out = iter_func(
            sim,
            penalty_weight=penalty_weight,
            UE_max_power=cfg.UE_max_power,
            UE_alpha=alpha,
            calc_grad_proj=use_proj,
            debug=False,
            return_stats=True,
        )
        P_grad, phi_grads, rate, _, _, _, stats = out
        sim.optimizer_step(P_grad, phi_grads)

        rate_mean = float(rate.mean().item())
        rates.append(rate_mean)

        # penalty adaptation
        main_e = max(float(stats["main_grad_energy"]), 1e-12)
        pen_unscaled_e = max(float(stats["penalty_grad_unscaled_energy"]), 1e-12)
        back_e = max(float(stats["backward_grad_energy"]), 1e-12)

        penalty_desired = np.sqrt(ratio_target * main_e / pen_unscaled_e)
        penalty_weight = (1 - ratio_smooth) * penalty_weight + ratio_smooth * penalty_desired
        penalty_weight = clamp(float(penalty_weight), 1e-4, 1e4)

        # alpha adaptation
        alpha = alpha_base * (alpha_target_back / back_e) ** alpha_exp
        alpha = clamp(float(alpha), 1e-4, 10.0)

        history.append({
            "iter": i,
            "rate": rate_mean,
            "penalty_weight": penalty_weight,
            "alpha": alpha,
            "main_grad_energy": main_e,
            "penalty_grad_unscaled_energy": pen_unscaled_e,
            "backward_grad_energy": back_e,
        })

    return {
        "rates": rates,
        "best_rate": float(max(rates)),
        "final_rate": float(rates[-1]),
        "history": history,
    }


def summarize_by_group(rows: Iterable[Dict], key_fields: List[str], value_field: str) -> List[Dict]:
    """Simple mean/std/count aggregation helper for long-table rows."""
    bucket: Dict[Tuple, List[float]] = {}
    sample_row: Dict[Tuple, Dict] = {}
    for r in rows:
        k = tuple(r[f] for f in key_fields)
        bucket.setdefault(k, []).append(float(r[value_field]))
        sample_row[k] = r

    out = []
    for k, vals in bucket.items():
        base = {f: sample_row[k][f] for f in key_fields}
        base.update({
            "count": len(vals),
            "mean": float(mean(vals)),
            "std": float(pstdev(vals)) if len(vals) > 1 else 0.0,
            "min": float(min(vals)),
            "max": float(max(vals)),
            "metric": value_field,
        })
        out.append(base)
    return out


def write_csv(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run_all(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds
    methods = args.methods

    # Optional: load per-method overrides from JSON
    # Format:
    # {
    #   "bs": {"lr_scale": 3.0, "penalty_init": 10.0},
    #   "ue_proj": {...}
    # }
    method_params = json.loads(json.dumps(DEFAULT_METHOD_PARAMS))
    if args.method_param_json:
        override = json.loads(Path(args.method_param_json).read_text(encoding="utf-8"))
        for m, d in override.items():
            if m in method_params:
                method_params[m].update(d)

    # ------------------------------------------------------------------
    # Shared base scenario (you can edit default experiment anchors here)
    # ------------------------------------------------------------------
    base_cfg = StackSurfaceConfig()
    base_cfg.layers = args.base_layers
    base_cfg.D_t = args.base_dt_over_lambda * base_cfg.light_lambda
    base_cfg.d = base_cfg.D_t / base_cfg.layers

    # Forward and backward noise are both configurable.
    # In this project the code multiplies random complex noise by sigma directly.
    # If you think sigma should represent variance instead of std, modify here.
    base_cfg.sigma = args.base_sigma
    base_cfg.sigma_back = args.base_sigma_back

    # ================================================================
    # 1) Comparison Among Different Methods
    # ================================================================
    exp1_rows = []
    for method in methods:
        for seed in seeds:
            traj = run_single_trajectory(
                method=method,
                cfg=base_cfg,
                hparams=method_params[method],
                seed=seed,
                n_iter=args.iters,
            )
            exp1_rows.append({
                "experiment": "comparison_methods",
                "method": method,
                "seed": seed,
                "layers": base_cfg.layers,
                "dt_over_lambda": args.base_dt_over_lambda,
                "sigma": base_cfg.sigma,
                "sigma_back": base_cfg.sigma_back,
                "iters": args.iters,
                "final_rate": traj["final_rate"],
                "best_rate": traj["best_rate"],
            })

    write_csv(out_dir / "exp1_comparison_methods_raw.csv", exp1_rows)
    write_csv(
        out_dir / "exp1_comparison_methods_summary_final.csv",
        summarize_by_group(exp1_rows, ["experiment", "method"], "final_rate"),
    )
    write_csv(
        out_dir / "exp1_comparison_methods_summary_best.csv",
        summarize_by_group(exp1_rows, ["experiment", "method"], "best_rate"),
    )

    # ================================================================
    # 2) Effect of Iteration Steps
    # ================================================================
    # We run max_iter once, then "cut" trajectories at selected steps.
    max_iter = max(args.step_list)
    exp2_curve_rows = []
    exp2_t95_rows = []

    for method in methods:
        # cache all trajectories for this method
        seed_trajs = {}
        seed_ref = {}
        for seed in seeds:
            traj = run_single_trajectory(
                method=method,
                cfg=base_cfg,
                hparams=method_params[method],
                seed=seed,
                n_iter=max_iter,
            )
            seed_trajs[seed] = traj
            # Define reference as best rate within the longest run.
            seed_ref[seed] = max(traj["rates"])

        for step in args.step_list:
            for seed in seeds:
                rate_at_step = seed_trajs[seed]["rates"][step - 1]
                near_opt = rate_at_step / max(seed_ref[seed], 1e-12)
                exp2_curve_rows.append({
                    "experiment": "effect_iteration_steps",
                    "method": method,
                    "seed": seed,
                    "step": step,
                    "rate": rate_at_step,
                    "near_opt": near_opt,
                })

        # Per-seed T95 / T98 diagnostics (useful for paper tables)
        for seed in seeds:
            rates = seed_trajs[seed]["rates"]
            ref = max(seed_ref[seed], 1e-12)
            t95 = None
            t98 = None
            for i, r in enumerate(rates, start=1):
                ratio = r / ref
                if t95 is None and ratio >= 0.95:
                    t95 = i
                if t98 is None and ratio >= 0.98:
                    t98 = i
            exp2_t95_rows.append({
                "experiment": "effect_iteration_steps",
                "method": method,
                "seed": seed,
                "t95": t95 if t95 is not None else max_iter + 1,
                "t98": t98 if t98 is not None else max_iter + 1,
            })

    write_csv(out_dir / "exp2_effect_iteration_steps_curve_raw.csv", exp2_curve_rows)
    write_csv(
        out_dir / "exp2_effect_iteration_steps_curve_summary_rate.csv",
        summarize_by_group(exp2_curve_rows, ["experiment", "method", "step"], "rate"),
    )
    write_csv(
        out_dir / "exp2_effect_iteration_steps_curve_summary_near_opt.csv",
        summarize_by_group(exp2_curve_rows, ["experiment", "method", "step"], "near_opt"),
    )
    write_csv(out_dir / "exp2_effect_iteration_steps_t95_t98_raw.csv", exp2_t95_rows)
    write_csv(
        out_dir / "exp2_effect_iteration_steps_t95_t98_summary.csv",
        summarize_by_group(exp2_t95_rows, ["experiment", "method"], "t95")
        + summarize_by_group(exp2_t95_rows, ["experiment", "method"], "t98"),
    )

    # ================================================================
    # 3) Effect of Background Noise Power (sigma_back)
    # ================================================================
    exp3_rows = []
    for noise_dbm in args.sigma_back_dbm_list:
        noise_power = dbm_to_watt(noise_dbm)

        for method in methods:
            for seed in seeds:
                cfg = StackSurfaceConfig()
                cfg.layers = base_cfg.layers
                cfg.D_t = base_cfg.D_t
                cfg.d = cfg.D_t / cfg.layers
                cfg.sigma = base_cfg.sigma
                cfg.sigma_back = noise_power

                traj = run_single_trajectory(
                    method=method,
                    cfg=cfg,
                    hparams=method_params[method],
                    seed=seed,
                    n_iter=args.iters,
                )
                exp3_rows.append({
                    "experiment": "effect_background_noise_power",
                    "method": method,
                    "seed": seed,
                    "sigma_back_dbm": noise_dbm,
                    "sigma_back": noise_power,
                    "final_rate": traj["final_rate"],
                    "best_rate": traj["best_rate"],
                })

    write_csv(out_dir / "exp3_effect_background_noise_raw.csv", exp3_rows)
    write_csv(
        out_dir / "exp3_effect_background_noise_summary_final.csv",
        summarize_by_group(exp3_rows, ["experiment", "method", "sigma_back_dbm"], "final_rate"),
    )

    # ================================================================
    # 4) Effect of SIM Elements per Layer and Antenna Size
    # ================================================================
    # We scan tuples of (atoms_num, M). A small set is recommended to control cost.
    exp4_rows = []
    for atoms_num in args.atoms_num_list:
        for M in args.antenna_size_list:
            for method in methods:
                for seed in seeds:
                    cfg = StackSurfaceConfig()
                    cfg.layers = base_cfg.layers
                    cfg.D_t = base_cfg.D_t
                    cfg.d = cfg.D_t / cfg.layers
                    cfg.sigma = base_cfg.sigma
                    cfg.sigma_back = base_cfg.sigma_back
                    cfg.atoms_num = int(atoms_num)
                    cfg.atoms_row_max = np.sqrt(cfg.atoms_num)
                    cfg.M = int(M)

                    # Keep total Tx power identical; ref signal internally follows M.
                    traj = run_single_trajectory(
                        method=method,
                        cfg=cfg,
                        hparams=method_params[method],
                        seed=seed,
                        n_iter=args.iters,
                    )
                    exp4_rows.append({
                        "experiment": "effect_elements_and_antenna_size",
                        "method": method,
                        "seed": seed,
                        "atoms_num": int(atoms_num),
                        "M": int(M),
                        "final_rate": traj["final_rate"],
                        "best_rate": traj["best_rate"],
                    })

    write_csv(out_dir / "exp4_effect_elements_antenna_raw.csv", exp4_rows)
    write_csv(
        out_dir / "exp4_effect_elements_antenna_summary_final.csv",
        summarize_by_group(exp4_rows, ["experiment", "method", "atoms_num", "M"], "final_rate"),
    )

    # ================================================================
    # 5) Effect of Number of SIM Layers
    # ================================================================
    exp5_rows = []
    for layers in args.layers_list:
        for method in methods:
            for seed in seeds:
                cfg = StackSurfaceConfig()
                cfg.layers = int(layers)
                cfg.D_t = base_cfg.D_t
                cfg.d = cfg.D_t / cfg.layers
                cfg.sigma = base_cfg.sigma
                cfg.sigma_back = base_cfg.sigma_back

                traj = run_single_trajectory(
                    method=method,
                    cfg=cfg,
                    hparams=method_params[method],
                    seed=seed,
                    n_iter=args.iters,
                )
                exp5_rows.append({
                    "experiment": "effect_number_of_layers",
                    "method": method,
                    "seed": seed,
                    "layers": int(layers),
                    "final_rate": traj["final_rate"],
                    "best_rate": traj["best_rate"],
                })

    write_csv(out_dir / "exp5_effect_number_layers_raw.csv", exp5_rows)
    write_csv(
        out_dir / "exp5_effect_number_layers_summary_final.csv",
        summarize_by_group(exp5_rows, ["experiment", "method", "layers"], "final_rate"),
    )

    # Save a run manifest for reproducibility.
    manifest = {
        "seeds": seeds,
        "methods": methods,
        "iters": args.iters,
        "step_list": args.step_list,
        "sigma_back_dbm_list": args.sigma_back_dbm_list,
        "atoms_num_list": args.atoms_num_list,
        "antenna_size_list": args.antenna_size_list,
        "layers_list": args.layers_list,
        "base_layers": args.base_layers,
        "base_dt_over_lambda": args.base_dt_over_lambda,
        "base_sigma": args.base_sigma,
        "base_sigma_back": args.base_sigma_back,
        "method_params": method_params,
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Done. Outputs written to: {out_dir}")


def parse_args():
    p = argparse.ArgumentParser(description="Run 5 paper experiments and export CSV tables")

    # Core controls
    p.add_argument("--out-dir", type=str, default="results/paper_experiments")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--methods", nargs="+", default=["ue", "ue_proj", "bs", "bs_proj"], choices=list(METHODS.keys()))
    p.add_argument("--iters", type=int, default=20, help="Main iteration count for exp1/3/4/5")

    # Exp2 iteration-step study
    p.add_argument("--step-list", nargs="+", type=int, default=[1, 2, 3, 5, 8, 10, 15, 20, 30, 50])

    # Shared base scenario anchors
    p.add_argument("--base-layers", type=int, default=5)
    p.add_argument("--base-dt-over-lambda", type=float, default=10.0)
    p.add_argument("--base-sigma", type=float, default=0.0)
    p.add_argument("--base-sigma-back", type=float, default=0.0)

    # Exp3 background-noise scan (in dBm)
    p.add_argument("--sigma-back-dbm-list", nargs="+", type=float, default=[-120, -110, -100, -90, -80])

    # Exp4 joint scan
    p.add_argument("--atoms-num-list", nargs="+", type=int, default=[36, 64, 100])
    p.add_argument("--antenna-size-list", nargs="+", type=int, default=[3, 4, 6])

    # Exp5 layer scan
    p.add_argument("--layers-list", nargs="+", type=int, default=[3, 4, 5, 6, 7])

    # Optional method param override JSON
    p.add_argument("--method-param-json", type=str, default="",
                   help="JSON file to override DEFAULT_METHOD_PARAMS")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(args)
