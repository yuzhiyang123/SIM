#!/usr/bin/env python3
"""Analyze split sweep_static_tuning JSON results as one dataset.

Main goals:
1) Treat multiple input JSON files as a single experiment dataset.
2) Group by dt_over_lambda (4 scenarios expected by default sweep).
3) For each scenario, evaluate 3 methods (ue / ue_proj / bs) on sum-rate.
4) Report rankings by both final_rate_mean and best_rate_mean.
5) Validate whether gradient-based optimization behaves normally.
6) Output top-2 configs for both normal and abnormal gradient behaviors.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

METHOD_ORDER = ["ue", "ue_proj", "bs"]
DT_DEFAULT_ORDER = [5.0, 10.0, 15.0, 20.0]
HYPERPARAMS = [
    "ratio_target",
    "ratio_smooth",
    "lr_scale",
    "lr_p_phi_ratio",
    "layers",
    "dt_over_lambda",
    "alpha_base",
    "alpha_target_back",
    "alpha_exp",
    "penalty_init",
]


@dataclass
class Dataset:
    rows: list[dict[str, Any]]
    per_seed_trials: list[dict[str, Any]]
    source_files: list[str]


def _normalize_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("aggregate_by_config"):
        return payload["aggregate_by_config"]

    if payload.get("per_seed_trials"):
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in payload["per_seed_trials"]:
            key = tuple(row.get(k) for k in ["method", *HYPERPARAMS])
            grouped[key].append(row)

        out: list[dict[str, Any]] = []
        for key, bucket in grouped.items():
            avg_rates = [float(x.get("avg_rate", 0.0)) for x in bucket]
            final_rates = [float(x.get("final_rate", 0.0)) for x in bucket]
            best_rates = [float(x.get("best_rate", 0.0)) for x in bucket]
            item = {
                "method": key[0],
                "seed_count": len(bucket),
                "avg_rate_mean": mean(avg_rates) if avg_rates else 0.0,
                "final_rate_mean": mean(final_rates) if final_rates else 0.0,
                "best_rate_mean": mean(best_rates) if best_rates else 0.0,
            }
            for i, hp in enumerate(HYPERPARAMS, start=1):
                item[hp] = key[i]
            out.append(item)
        return out

    raise ValueError("JSON must contain either aggregate_by_config or per_seed_trials")


def _config_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(k) for k in ["method", *HYPERPARAMS])


def merge_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_config_key(row)].append(row)

    out: list[dict[str, Any]] = []
    for key, bucket in grouped.items():
        seed_count = sum(int(x.get("seed_count", 0)) for x in bucket)

        def wavg(metric: str) -> float:
            num = 0.0
            den = 0.0
            for x in bucket:
                w = float(x.get("seed_count", 0))
                num += w * float(x.get(metric, 0.0))
                den += w
            if den <= 0:
                return mean(float(x.get(metric, 0.0)) for x in bucket)
            return num / den

        item = {
            "method": key[0],
            "seed_count": seed_count,
            "avg_rate_mean": wavg("avg_rate_mean"),
            "final_rate_mean": wavg("final_rate_mean"),
            "best_rate_mean": wavg("best_rate_mean"),
        }
        for i, hp in enumerate(HYPERPARAMS, start=1):
            item[hp] = key[i]
        out.append(item)

    return out


def load_dataset(json_paths: list[Path]) -> Dataset:
    all_rows: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    names: list[str] = []

    for path in json_paths:
        payload = json.loads(path.read_text())
        rows = _normalize_rows(payload)
        all_rows.extend(rows)
        all_trials.extend(payload.get("per_seed_trials", []))
        names.append(path.name)

    merged_rows = merge_aggregate_rows(all_rows)
    return Dataset(rows=merged_rows, per_seed_trials=all_trials, source_files=names)


def compact_config(row: dict[str, Any]) -> dict[str, Any]:
    return {hp: row.get(hp) for hp in HYPERPARAMS}


def rank_within_dt(rows: list[dict[str, Any]], dt: float, method: str, metric: str, top_k: int = 3) -> list[dict[str, Any]]:
    subset = [
        r for r in rows
        if r.get("method") == method and float(r.get("dt_over_lambda", -1)) == float(dt)
    ]
    subset.sort(key=lambda r: float(r.get(metric, 0.0)), reverse=True)
    return subset[:top_k]


def all_dt_values(rows: list[dict[str, Any]]) -> list[float]:
    dts = sorted({float(r.get("dt_over_lambda")) for r in rows if r.get("dt_over_lambda") is not None})
    return dts if dts else DT_DEFAULT_ORDER


def analyze_gradient_health(per_seed_trials: list[dict[str, Any]]) -> dict[str, Any]:
    verdict = "unknown"
    reasons: list[str] = []
    healthy: list[dict[str, Any]] = []
    unhealthy: list[dict[str, Any]] = []

    if not per_seed_trials:
        return {
            "verdict": "unknown",
            "reason": "No per_seed_trials/history in JSON; cannot verify gradient behavior.",
            "best_normal": [],
            "best_abnormal": [],
        }

    for t in per_seed_trials:
        hist = t.get("history") or []
        if not hist:
            continue

        penalties = [float(x.get("penalty_weight", 0.0)) for x in hist]
        alphas = [float(x.get("alpha", 0.0)) for x in hist]
        losses = [float(x.get("loss", 0.0)) for x in hist]
        rates = [float(x.get("rate", 0.0)) for x in hist]
        mains = [float(x.get("main_grad_energy", 0.0)) for x in hist]
        pens = [float(x.get("penalty_grad_unscaled_energy", 0.0)) for x in hist]
        backs = [float(x.get("backward_grad_energy", 0.0)) for x in hist]

        finite_ok = all(
            x == x and abs(x) < 1e15
            for seq in [penalties, alphas, losses, rates, mains, pens, backs]
            for x in seq
        )
        positive_grad = all(x > 0 for x in mains + pens + backs if x is not None)
        rate_improve = (rates[-1] - rates[0]) >= -1e-6 if len(rates) >= 2 else True
        range_ok = (
            all(1e-4 <= x <= 1e4 for x in penalties)
            and all(1e-4 <= x <= 10.0 for x in alphas)
        )

        row = {
            "method": t.get("method"),
            "seed": t.get("seed"),
            "avg_rate": float(t.get("avg_rate", 0.0)),
            "final_rate": float(t.get("final_rate", 0.0)),
            "best_rate": float(t.get("best_rate", 0.0)),
            "config": compact_config(t),
            "checks": {
                "finite_ok": finite_ok,
                "positive_grad": positive_grad,
                "rate_improve": rate_improve,
                "range_ok": range_ok,
            },
        }

        is_healthy = finite_ok and positive_grad and range_ok and rate_improve
        if is_healthy:
            healthy.append(row)
        else:
            unhealthy.append(row)

    if not healthy and not unhealthy:
        return {
            "verdict": "unknown",
            "reason": "per_seed_trials exists but no history found.",
            "best_normal": [],
            "best_abnormal": [],
        }

    if unhealthy:
        verdict = "abnormal_detected"
        reasons.append(f"Found {len(unhealthy)} abnormal trials out of {len(healthy) + len(unhealthy)} with history.")
    else:
        verdict = "normal"
        reasons.append("All checked trials with history satisfy finite/positive/range/improvement checks.")

    healthy.sort(key=lambda r: r["final_rate"], reverse=True)
    unhealthy.sort(key=lambda r: r["final_rate"], reverse=True)

    return {
        "verdict": verdict,
        "reason": " ".join(reasons),
        "best_normal": healthy[:2],
        "best_abnormal": unhealthy[:2],
    }


def print_dt_method_report(dataset: Dataset, top_k: int) -> None:
    dts = all_dt_values(dataset.rows)
    print("\n=== dt_over_lambda 分类分析（4个场景）===")
    for dt in dts:
        print(f"\n[dt_over_lambda = {dt}]" )
        for method in METHOD_ORDER:
            top_final = rank_within_dt(dataset.rows, dt, method, "final_rate_mean", top_k=top_k)
            top_best = rank_within_dt(dataset.rows, dt, method, "best_rate_mean", top_k=top_k)
            if not top_final and not top_best:
                print(f"- {method}: 无数据")
                continue

            print(f"- {method}")
            if top_final:
                row = top_final[0]
                print(
                    f"  final最佳: final_rate_mean={row['final_rate_mean']:.6f}, "
                    f"best_rate_mean={row.get('best_rate_mean', 0.0):.6f}, "
                    f"avg_rate_mean={row.get('avg_rate_mean', 0.0):.6f}"
                )
                print("    配置: " + ", ".join(f"{k}={row.get(k)}" for k in HYPERPARAMS))
            if top_best:
                row = top_best[0]
                print(
                    f"  max最佳:   best_rate_mean={row['best_rate_mean']:.6f}, "
                    f"final_rate_mean={row.get('final_rate_mean', 0.0):.6f}, "
                    f"avg_rate_mean={row.get('avg_rate_mean', 0.0):.6f}"
                )
                print("    配置: " + ", ".join(f"{k}={row.get(k)}" for k in HYPERPARAMS))


def print_gradient_report(health: dict[str, Any]) -> None:
    print("\n=== 梯度算法工作状态检查 ===")
    print(f"结论: {health['verdict']}")
    print(f"说明: {health['reason']}")

    print("\n正常情况下的两个最佳配置（按final_rate排序）:")
    if not health["best_normal"]:
        print("- 无（或无法判定）")
    for idx, row in enumerate(health["best_normal"], start=1):
        print(
            f"- #{idx} method={row['method']} seed={row['seed']} "
            f"final={row['final_rate']:.6f} best={row['best_rate']:.6f} avg={row['avg_rate']:.6f}"
        )
        print("  配置: " + ", ".join(f"{k}={v}" for k, v in row["config"].items()))

    print("\n不正常情况下的两个最佳配置（按final_rate排序）:")
    if not health["best_abnormal"]:
        print("- 无（本次未检测到异常样本）")
    for idx, row in enumerate(health["best_abnormal"], start=1):
        chk = row["checks"]
        print(
            f"- #{idx} method={row['method']} seed={row['seed']} "
            f"final={row['final_rate']:.6f} best={row['best_rate']:.6f} avg={row['avg_rate']:.6f} "
            f"checks={chk}"
        )
        print("  配置: " + ", ".join(f"{k}={v}" for k, v in row["config"].items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze one logical sweep dataset split across multiple JSON files."
    )
    parser.add_argument(
        "json_files",
        nargs="*",
        type=Path,
        default=[Path("sweep_static_tuning.json"), Path("sweep_static_tuning_2.json")],
        help="Input JSON parts (will be merged as one dataset).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    missing = [str(p) for p in args.json_files if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing JSON file(s): " + ", ".join(missing)
        )

    dataset = load_dataset(args.json_files)
    print("Analyze sweep_static_tuning outputs (merged split files as one dataset)")
    print("Source files:", ", ".join(dataset.source_files))
    print_dt_method_report(dataset, args.top_k)

    health = analyze_gradient_health(dataset.per_seed_trials)
    print_gradient_report(health)

    if args.save_json:
        dts = all_dt_values(dataset.rows)
        output: dict[str, Any] = {
            "source_files": dataset.source_files,
            "dt_analysis": {},
            "gradient_health": health,
        }
        for dt in dts:
            output["dt_analysis"][str(dt)] = {}
            for method in METHOD_ORDER:
                output["dt_analysis"][str(dt)][method] = {
                    "top_final": rank_within_dt(dataset.rows, dt, method, "final_rate_mean", top_k=args.top_k),
                    "top_best": rank_within_dt(dataset.rows, dt, method, "best_rate_mean", top_k=args.top_k),
                }
        args.save_json.write_text(json.dumps(output, indent=2, ensure_ascii=False))
        print(f"\nSaved analysis JSON to: {args.save_json}")


if __name__ == "__main__":
    main()
