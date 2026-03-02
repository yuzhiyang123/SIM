"""
Static optimization parameter sweep for UE-ZF / BS-ZF / UE-ZF-proj / BS-ZF-proj.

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
    "bs_proj": (iter_BS_ZF, True),
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def run_trial(method: str, base_params: StackSurfaceConfig, seed: int, n_iter: int,
              ratio_target: float, ratio_smooth: float,
              lr_scale: float,
              lr_p_phi_ratio: float,
              layers: int,
              dt_over_lambda: float,
              alpha_base: float, alpha_target_back: float, alpha_exp: float,
              penalty_init: float,
              penalty_min: float = 1e-4,
              penalty_max: float = 1e4,
              alpha_min: float = 1e-4,
              alpha_max: float = 10.0):
    params_dict = asdict(base_params)
    params_dict["optimizer"] = dict(params_dict["optimizer"])
    params_dict["layers"] = int(layers)
    params_dict["D_t"] = float(dt_over_lambda) * float(params_dict["light_lambda"])
    params_dict["d"] = float(params_dict["D_t"]) / float(params_dict["layers"])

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
        args.layers,
        args.dt_over_lambda,
        args.alpha_base,
        args.alpha_target_back,
        args.alpha_exp,
        args.penalty_init,
    ))


def make_config_key(method, ratio_target, ratio_smooth, lr_scale, lr_p_phi_ratio, layers, dt_over_lambda,
                    alpha_base, alpha_target_back, alpha_exp, penalty_init):
    return (
        method,
        float(ratio_target),
        float(ratio_smooth),
        float(lr_scale),
        float(lr_p_phi_ratio),
        int(layers),
        float(dt_over_lambda),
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
            row["lr_p_phi_ratio"], row["layers"], row["dt_over_lambda"],
            row["alpha_base"], row["alpha_target_back"], row["alpha_exp"], row["penalty_init"],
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
            "layers": key[5],
            "dt_over_lambda": key[6],
            "alpha_base": key[7],
            "alpha_target_back": key[8],
            "alpha_exp": key[9],
            "penalty_init": key[10],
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


def trial_id(trial_like):
    return make_config_key(
        trial_like["method"], trial_like["ratio_target"], trial_like["ratio_smooth"],
        trial_like["lr_scale"], trial_like["lr_p_phi_ratio"], trial_like["layers"],
        trial_like["dt_over_lambda"], trial_like["alpha_base"],
        trial_like["alpha_target_back"], trial_like["alpha_exp"], trial_like["penalty_init"],
    ) + (int(trial_like["seed"]),)


def dump_progress(out_path: Path, seeds, grid, results):
    ordered = sorted(results, key=lambda x: x["avg_rate"], reverse=True)
    payload = {
        "seeds": seeds,
        "seed_count": len(seeds),
        "config_count": len(grid),
        "completed_trial_count": len(ordered),
        "per_seed_trials": ordered,
        "aggregate_by_config": aggregate_trials(ordered),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp_path.replace(out_path)


def load_resume_trials(out_path: Path):
    if not out_path.exists():
        return []
    payload = json.loads(out_path.read_text())
    return payload.get("per_seed_trials", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["ue", "ue_proj", "bs", "bs_proj"], choices=list(METHODS.keys()))
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Explicit seed list, e.g. --seeds 0 1 2 ... .")
    parser.add_argument("--num-seeds", type=int, default=20,
                        help="If --seeds is not given, use contiguous seeds [seed-start, seed-start+num-seeds).")
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--ratio-target", nargs="+", type=float, default=[0.2,0.5,1.0])
    parser.add_argument("--ratio-smooth", nargs="+", type=float, default=[0.2,0.5,1.0])
    parser.add_argument("--lr-scale", nargs="+", type=float, default=[1.0, 2.0, 5.0])
    parser.add_argument("--lr-p-phi-ratio", nargs="+", type=float, default=[0.25, 0.16, 0.09, 0.01],
                        help="Relative ratio of lr_P/lr_phi. Implemented as lr_P*=sqrt(r), lr_phi/=sqrt(r).")
    parser.add_argument("--layers", nargs="+", type=int, default=[4, 5, 6])
    parser.add_argument("--dt-over-lambda", nargs="+", type=float, default=[5.0, 10.0, 15.0, 20.0],
                        help="Scan D_t/self.light_lambda via D_t = ratio * light_lambda.")
    parser.add_argument("--alpha-base", nargs="+", type=float, default=[0.03, 0.1, 0.3, 1])
    parser.add_argument("--alpha-target-back", nargs="+", type=float, default=[1e-4, 1e-3, 1e-2])
    parser.add_argument("--alpha-exp", nargs="+", type=float, default=[0.2, 0.5])
    parser.add_argument("--penalty-init", nargs="+", type=float, default=[5.0, 10.0, 20.0, 50.0])
    parser.add_argument("--out", type=str, default="results/sweep_static_tuning.json")
    parser.add_argument("--flush-every", type=int, default=1,
                        help="Dump JSON progress every N finished trials. 1 means always resumable.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from --out by skipping trials already present in per_seed_trials.")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else list(range(args.seed_start, args.seed_start + args.num_seeds))

    params = StackSurfaceConfig()
    grid = build_grid(args)
    out_path = Path(args.out)

    results = []
    completed = set()
    if args.resume:
        for prev in load_resume_trials(out_path):
            if "seed" not in prev:
                continue
            results.append(prev)
            completed.add(trial_id(prev))
        if completed:
            print(f"Resume enabled: loaded {len(completed)} completed trials from {out_path}")

    total_trials = len(seeds) * len(grid)
    flush_every = max(int(args.flush_every), 1)

    print(f"Start sweep: seeds={len(seeds)}, configs={len(grid)}, total_trials={total_trials}")
    finished = len(completed)
    since_flush = 0

    try:
        for seed in seeds:
            for (method, ratio_target, ratio_smooth, lr_scale, lr_p_phi_ratio, layers, dt_over_lambda,
                 alpha_base, alpha_target_back, alpha_exp, penalty_init) in grid:
                current_id = make_config_key(
                    method, ratio_target, ratio_smooth, lr_scale, lr_p_phi_ratio,
                    layers, dt_over_lambda, alpha_base, alpha_target_back, alpha_exp, penalty_init,
                ) + (int(seed),)
                if current_id in completed:
                    continue

                trial = run_trial(
                    method=method,
                    base_params=params,
                    seed=seed,
                    n_iter=args.iters,
                    ratio_target=ratio_target,
                    ratio_smooth=ratio_smooth,
                    lr_scale=lr_scale,
                    lr_p_phi_ratio=lr_p_phi_ratio,
                    layers=layers,
                    dt_over_lambda=dt_over_lambda,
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
                    "layers": layers,
                    "dt_over_lambda": dt_over_lambda,
                    "alpha_base": alpha_base,
                    "alpha_target_back": alpha_target_back,
                    "alpha_exp": alpha_exp,
                    "penalty_init": penalty_init,
                })
                results.append(trial)
                completed.add(current_id)

                finished += 1
                since_flush += 1
                if finished % 500 == 499:
                    print(f"Progress: {finished}/{total_trials} trials")
                if since_flush >= flush_every:
                    dump_progress(out_path, seeds, grid, results)
                    since_flush = 0
                    print(f"Checkpoint saved to: {out_path}")
    except KeyboardInterrupt:
        print("Interrupted by user. Writing latest checkpoint...")
    finally:
        dump_progress(out_path, seeds, grid, results)
        print(f"Sweep finished/interrupted. Saved JSON to: {out_path}")


if __name__ == "__main__":
    main()
