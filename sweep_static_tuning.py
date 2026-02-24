"""
Static optimization parameter sweep for UE-ZF / BS-ZF / UE-ZF-proj.

Focus:
1) Balance two gradient parts (main vs penalty) by adaptive penalty_weight.
2) Globally scale learning rate (lr_P/lr_phi).
3) Adapt alpha (UE_alpha) using overall backward gradient magnitude.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from SIM_basis import StackedSurface
from iter_old import iter_UE_ZF, iter_BS_ZF
from setup import StackSurfaceConfig


METHODS = {
    "ue": (iter_UE_ZF, False),
    "ue_proj": (iter_UE_ZF, True),
    "bs": (iter_BS_ZF, False),
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def run_trial(method: str, base_params: StackSurfaceConfig, seed: int, n_iter: int,
              ratio_target: float, ratio_smooth: float,
              lr_scale: float,
              lr_p_phi_ratio: float,
              alpha_base: float, alpha_target_back: float, alpha_exp: float,
              penalty_init: float,
              penalty_min: float = 1e-4,
              penalty_max: float = 1e4,
              alpha_min: float = 1e-4,
              alpha_max: float = 10.0):
    params_dict = asdict(base_params)
    params_dict["optimizer"] = dict(params_dict["optimizer"])
    ratio = max(float(lr_p_phi_ratio), 1e-8)
    ratio_sqrt = np.sqrt(ratio)
    params_dict["optimizer"]["lr_P"] *= lr_scale * ratio_sqrt
    params_dict["optimizer"]["lr_phi"] *= lr_scale / ratio_sqrt

    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    iter_func, use_proj = METHODS[method]

    penalty_weight = float(penalty_init)
    alpha = float(alpha_base)

    rates = []
    logs = []

    for i in range(n_iter):
        out = iter_func(
            sim,
            penalty_weight=penalty_weight,
            UE_max_power=base_params.UE_max_power,
            UE_alpha=alpha,
            calc_grad_proj=use_proj,
            debug=False,
            return_stats=True,
        )
        P_grad, phi_grads, rate, _, _, loss, stats = out
        sim.optimizer_step(P_grad, phi_grads)

        rate_mean = rate.mean().item()
        rates.append(rate_mean)

        main_e = max(stats["main_grad_energy"], 1e-12)
        pen_unscaled_e = max(stats["penalty_grad_unscaled_energy"], 1e-12)
        back_e = max(stats["backward_grad_energy"], 1e-12)

        # Want (penalty_scaled_energy / main_energy) ~= ratio_target.
        penalty_desired = np.sqrt(ratio_target * main_e / pen_unscaled_e)
        penalty_weight = (1 - ratio_smooth) * penalty_weight + ratio_smooth * penalty_desired
        penalty_weight = clamp(float(penalty_weight), penalty_min, penalty_max)

        # alpha adapted from backward gradient scale.
        alpha = alpha_base * (alpha_target_back / back_e) ** alpha_exp
        alpha = clamp(float(alpha), alpha_min, alpha_max)

        logs.append({
            "iter": i,
            "rate": rate_mean,
            "loss": float(loss.item()) if hasattr(loss, "item") else float(loss),
            "penalty_weight": penalty_weight,
            "alpha": alpha,
            "main_grad_energy": main_e,
            "penalty_grad_unscaled_energy": pen_unscaled_e,
            "backward_grad_energy": back_e,
        })

    return {
        "method": method,
        "seed": seed,
        "avg_rate": float(np.mean(rates)),
        "final_rate": float(rates[-1]),
        "best_rate": float(np.max(rates)),
        "last_penalty_weight": float(penalty_weight),
        "last_alpha": float(alpha),
        "history": logs,
    }


def build_grid(args):
    return list(itertools.product(
        args.methods,
        args.ratio_target,
        args.ratio_smooth,
        args.lr_scale,
        args.lr_p_phi_ratio,
        args.alpha_base,
        args.alpha_target_back,
        args.alpha_exp,
        args.penalty_init,
    ))


def make_config_key(method, ratio_target, ratio_smooth, lr_scale, lr_p_phi_ratio,
                    alpha_base, alpha_target_back, alpha_exp, penalty_init):
    return (
        method,
        float(ratio_target),
        float(ratio_smooth),
        float(lr_scale),
        float(lr_p_phi_ratio),
        float(alpha_base),
        float(alpha_target_back),
        float(alpha_exp),
        float(penalty_init),
    )


def aggregate_trials(trials):
    grouped = {}
    for row in trials:
        key = make_config_key(
            row["method"], row["ratio_target"], row["ratio_smooth"], row["lr_scale"],
            row["lr_p_phi_ratio"], row["alpha_base"], row["alpha_target_back"], row["alpha_exp"], row["penalty_init"],
        )
        grouped.setdefault(key, []).append(row)

    summary = []
    for key, rows in grouped.items():
        avg_rates = [r["avg_rate"] for r in rows]
        final_rates = [r["final_rate"] for r in rows]
        best_rates = [r["best_rate"] for r in rows]
        summary.append({
            "method": key[0],
            "ratio_target": key[1],
            "ratio_smooth": key[2],
            "lr_scale": key[3],
            "lr_p_phi_ratio": key[4],
            "alpha_base": key[5],
            "alpha_target_back": key[6],
            "alpha_exp": key[7],
            "penalty_init": key[8],
            "seed_count": len(rows),
            "avg_rate_mean": float(mean(avg_rates)),
            "avg_rate_std": float(pstdev(avg_rates)) if len(avg_rates) > 1 else 0.0,
            "final_rate_mean": float(mean(final_rates)),
            "final_rate_std": float(pstdev(final_rates)) if len(final_rates) > 1 else 0.0,
            "best_rate_mean": float(mean(best_rates)),
            "best_rate_std": float(pstdev(best_rates)) if len(best_rates) > 1 else 0.0,
        })

    summary.sort(key=lambda x: x["avg_rate_mean"], reverse=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["ue", "ue_proj", "bs"], choices=list(METHODS.keys()))
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Explicit seed list, e.g. --seeds 0 1 2 ... .")
    parser.add_argument("--num-seeds", type=int, default=20,
                        help="If --seeds is not given, use contiguous seeds [seed-start, seed-start+num-seeds).")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ratio-target", nargs="+", type=float, default=[0.2, 0.5, 1.0])
    parser.add_argument("--ratio-smooth", nargs="+", type=float, default=[0.2])
    parser.add_argument("--lr-scale", nargs="+", type=float, default=[0.3, 1.0, 2.0])
    parser.add_argument("--lr-p-phi-ratio", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                        help="Relative ratio of lr_P/lr_phi. Implemented as lr_P*=sqrt(r), lr_phi/=sqrt(r).")
    parser.add_argument("--alpha-base", nargs="+", type=float, default=[0.03, 0.1, 0.3])
    parser.add_argument("--alpha-target-back", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2])
    parser.add_argument("--alpha-exp", nargs="+", type=float, default=[0.2, 0.5])
    parser.add_argument("--penalty-init", nargs="+", type=float, default=[10.0, 30.0, 50.0])
    parser.add_argument("--out", type=str, default="results/sweep_static_tuning.json")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else list(range(args.seed_start, args.seed_start + args.num_seeds))

    params = StackSurfaceConfig()
    grid = build_grid(args)

    results = []
    print(f"Run sweep with {len(seeds)} seeds: {seeds[:5]}{'...' if len(seeds) > 5 else ''}")
    for seed in seeds:
        for (method, ratio_target, ratio_smooth, lr_scale, lr_p_phi_ratio,
             alpha_base, alpha_target_back, alpha_exp, penalty_init) in grid:
            trial = run_trial(
                method=method,
                base_params=params,
                seed=seed,
                n_iter=args.iters,
                ratio_target=ratio_target,
                ratio_smooth=ratio_smooth,
                lr_scale=lr_scale,
                lr_p_phi_ratio=lr_p_phi_ratio,
                alpha_base=alpha_base,
                alpha_target_back=alpha_target_back,
                alpha_exp=alpha_exp,
                penalty_init=penalty_init,
            )
            trial.update({
                "ratio_target": ratio_target,
                "ratio_smooth": ratio_smooth,
                "lr_scale": lr_scale,
                "lr_p_phi_ratio": lr_p_phi_ratio,
                "alpha_base": alpha_base,
                "alpha_target_back": alpha_target_back,
                "alpha_exp": alpha_exp,
                "penalty_init": penalty_init,
            })
            results.append(trial)
            print(
                f"seed={seed} method={method} final={trial['final_rate']:.4f} avg={trial['avg_rate']:.4f} "
                f"lr_scale={lr_scale} lrP/lrPhi={lr_p_phi_ratio}"
            )

    results = sorted(results, key=lambda x: x["avg_rate"], reverse=True)
    aggregate = aggregate_trials(results)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_payload = {
        "seeds": seeds,
        "seed_count": len(seeds),
        "per_seed_trials": results,
        "aggregate_by_config": aggregate,
    }
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False))

    print("\nTop-10 by avg_rate_mean (aggregated over seeds):")
    for row in aggregate[:10]:
        print(
            f"{row['method']:8s} avg={row['avg_rate_mean']:.4f}±{row['avg_rate_std']:.4f} "
            f"final={row['final_rate_mean']:.4f}±{row['final_rate_std']:.4f} seeds={row['seed_count']} "
            f"ratio_t={row['ratio_target']} lr_scale={row['lr_scale']} lrP/lrPhi={row['lr_p_phi_ratio']} "
            f"a_base={row['alpha_base']} a_tgt={row['alpha_target_back']} a_exp={row['alpha_exp']} "
            f"pen0={row['penalty_init']}"
        )


if __name__ == "__main__":
    main()
