#!/usr/bin/env python3
"""Analyze sweep_static_tuning JSON outputs across two conditions.

Primary metric is sum-rate (avg_rate_mean / avg_rate). The script reports:
1) good hyper-parameter regions per method,
2) dt_over_lambda values where UE-proj/BS are closest to UE,
3) next-search focus via a sensitivity heuristic,
4) condition-A vs condition-B comparison,
5) convergence-process diagnostics from per-seed history (if present).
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
class ConditionData:
    name: str
    rows: list[dict[str, Any]]
    per_seed_trials: list[dict[str, Any]]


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
            rates = [float(x.get("avg_rate", 0.0)) for x in bucket]
            item = {
                "method": key[0],
                "avg_rate_mean": mean(rates) if rates else 0.0,
                "seed_count": len(bucket),
            }
            for i, hp in enumerate(HYPERPARAMS, start=1):
                item[hp] = key[i]
            out.append(item)
        return out

    raise ValueError("JSON must contain either aggregate_by_config or per_seed_trials")


def load_condition(path: Path, name: str | None = None) -> ConditionData:
    payload = json.loads(path.read_text())
    return ConditionData(
        name=name or path.stem,
        rows=_normalize_rows(payload),
        per_seed_trials=payload.get("per_seed_trials", []),
    )


def pick_top_configs(rows: list[dict[str, Any]], method: str, top_k: int) -> list[dict[str, Any]]:
    subset = [r for r in rows if r.get("method") == method]
    subset.sort(key=lambda r: float(r.get("avg_rate_mean", 0.0)), reverse=True)
    return subset[:top_k]


def summarize_good_hparams(rows: list[dict[str, Any]], method: str, top_k: int) -> dict[str, Any]:
    top = pick_top_configs(rows, method, top_k)
    if not top:
        return {"method": method, "top": [], "hot_values": {}}

    hot_values: dict[str, list[tuple[Any, int]]] = {}
    for hp in HYPERPARAMS:
        cnt: dict[Any, int] = defaultdict(int)
        for row in top:
            cnt[row.get(hp)] += 1
        hot_values[hp] = sorted(cnt.items(), key=lambda x: (-x[1], str(x[0])))
    return {"method": method, "top": top, "hot_values": hot_values}


def compact_config(row: dict[str, Any]) -> dict[str, Any]:
    return {hp: row.get(hp) for hp in HYPERPARAMS}


def best_by_method_dt(rows: list[dict[str, Any]]) -> dict[str, dict[float, dict[str, Any]]]:
    table: dict[str, dict[float, dict[str, Any]]] = {m: {} for m in METHOD_ORDER}
    for row in rows:
        method = row.get("method")
        if method not in table:
            continue
        dt = float(row.get("dt_over_lambda"))
        old = table[method].get(dt)
        if old is None or float(row.get("avg_rate_mean", 0.0)) > float(old.get("avg_rate_mean", 0.0)):
            table[method][dt] = row
    return table


def compute_dt_gap_report(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best = best_by_method_dt(rows)
    dts = sorted(set(best["ue"].keys()) & set(best["ue_proj"].keys()) & set(best["bs"].keys()))
    report = []
    for dt in dts:
        ue = float(best["ue"][dt]["avg_rate_mean"])
        ue_proj = float(best["ue_proj"][dt]["avg_rate_mean"])
        bs = float(best["bs"][dt]["avg_rate_mean"])
        gap_proj = abs(ue - ue_proj)
        gap_bs = abs(ue - bs)
        report.append(
            {
                "dt_over_lambda": dt,
                "ue_best": ue,
                "ue_proj_best": ue_proj,
                "bs_best": bs,
                "gap_ue_vs_ue_proj": gap_proj,
                "gap_ue_vs_bs": gap_bs,
                "combined_gap": gap_proj + gap_bs,
            }
        )
    report.sort(key=lambda x: x["combined_gap"])
    return report


def parameter_sensitivity(rows: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    subset = [r for r in rows if r.get("method") == method]
    if not subset:
        return []

    out = []
    for hp in HYPERPARAMS:
        bucket: dict[Any, list[float]] = defaultdict(list)
        for r in subset:
            bucket[r.get(hp)].append(float(r.get("avg_rate_mean", 0.0)))
        value_stats = [(v, mean(vals), len(vals)) for v, vals in bucket.items()]
        value_stats.sort(key=lambda x: x[1], reverse=True)
        rate_means = [x[1] for x in value_stats]
        spread = (max(rate_means) - min(rate_means)) if rate_means else 0.0
        out.append(
            {
                "hyperparam": hp,
                "spread": spread,
                "best_value": value_stats[0][0] if value_stats else None,
                "best_value_mean_rate": value_stats[0][1] if value_stats else None,
            }
        )
    out.sort(key=lambda x: x["spread"], reverse=True)
    return out


def _iter_to_target(rate_seq: list[float], target: float) -> int:
    for idx, x in enumerate(rate_seq):
        if x >= target:
            return idx
    return len(rate_seq) - 1 if rate_seq else -1


def convergence_summary(per_seed_trials: list[dict[str, Any]], method: str) -> dict[str, Any] | None:
    trials = [x for x in per_seed_trials if x.get("method") == method and x.get("history")]
    if not trials:
        return None

    early_vals, final_vals, best_vals, speed90, improve = [], [], [], [], []
    for t in trials:
        hist = t.get("history", [])
        rates = [float(h.get("rate", 0.0)) for h in hist]
        if not rates:
            continue
        early = rates[min(2, len(rates) - 1)]
        final = rates[-1]
        best = max(rates)
        target = early + 0.9 * (best - early)
        early_vals.append(early)
        final_vals.append(final)
        best_vals.append(best)
        speed90.append(_iter_to_target(rates, target))
        improve.append(final - rates[0])

    if not early_vals:
        return None

    return {
        "trial_count": len(early_vals),
        "early_iter2_mean": mean(early_vals),
        "final_mean": mean(final_vals),
        "best_mean": mean(best_vals),
        "improvement_mean": mean(improve),
        "iter_to_90pct_mean": mean(speed90),
    }


def condition_comparison(cond_a: ConditionData, cond_b: ConditionData) -> dict[str, Any]:
    out: dict[str, Any] = {"per_method": {}, "dt_gap": {}}
    for method in METHOD_ORDER:
        top_a = pick_top_configs(cond_a.rows, method, 1)
        top_b = pick_top_configs(cond_b.rows, method, 1)
        if not top_a or not top_b:
            out["per_method"][method] = None
            continue
        a_rate = float(top_a[0].get("avg_rate_mean", 0.0))
        b_rate = float(top_b[0].get("avg_rate_mean", 0.0))
        out["per_method"][method] = {
            "best_rate_a": a_rate,
            "best_rate_b": b_rate,
            "delta_b_minus_a": b_rate - a_rate,
            "best_config_a": compact_config(top_a[0]),
            "best_config_b": compact_config(top_b[0]),
            "better_condition": cond_b.name if b_rate > a_rate else cond_a.name,
        }
    report_a = compute_dt_gap_report(cond_a.rows)
    report_b = compute_dt_gap_report(cond_b.rows)
    out["dt_gap"]["best_a"] = report_a[0] if report_a else None
    out["dt_gap"]["best_b"] = report_b[0] if report_b else None
    return out


def paper_notes(cond_a: ConditionData, cond_b: ConditionData, top_k: int) -> list[str]:
    lines: list[str] = []
    cmp = condition_comparison(cond_a, cond_b)
    for method in METHOD_ORDER:
        row = cmp["per_method"].get(method)
        if not row:
            continue
        lines.append(
            f"{method.upper()}在{row['better_condition']}条件下达到更高最佳和速率，"
            f"Δ(B-A)={row['delta_b_minus_a']:.4f}。"
        )

    for cond in (cond_a, cond_b):
        dt_report = compute_dt_gap_report(cond.rows)
        if dt_report:
            best = dt_report[0]
            lines.append(
                f"在{cond.name}条件下，dt_over_lambda={best['dt_over_lambda']}时"
                f"算法间差距最小（combined gap={best['combined_gap']:.4f}）。"
            )

        for method in METHOD_ORDER:
            conv = convergence_summary(cond.per_seed_trials, method)
            if conv is None:
                continue
            lines.append(
                f"{cond.name}/{method}: 从初始到最终平均提升{conv['improvement_mean']:.4f}，"
                f"达到90%峰值平均需{conv['iter_to_90pct_mean']:.2f}步。"
            )

        for method in METHOD_ORDER:
            sens = parameter_sensitivity(cond.rows, method)
            focus = ", ".join(x["hyperparam"] for x in sens[:3])
            if focus:
                lines.append(f"下一轮{cond.name}/{method}建议优先细化参数：{focus}。")
    return lines


def print_condition_report(cond: ConditionData, top_k: int) -> None:
    print(f"\n=== Condition: {cond.name} ===")
    print("\n[1] Good hyper-parameter regions (top configs by avg_rate_mean)")
    for method in METHOD_ORDER:
        summary = summarize_good_hparams(cond.rows, method, top_k)
        if not summary["top"]:
            print(f"- {method}: no data")
            continue
        best = summary["top"][0]
        print(f"\n- {method}: best avg_rate_mean={best['avg_rate_mean']:.6f}")
        hp_line = ", ".join(f"{k}={best[k]}" for k in HYPERPARAMS)
        print(f"  best config: {hp_line}")
        print("  frequent values among top configs:")
        for hp in HYPERPARAMS:
            top_vals = summary["hot_values"][hp][:3]
            txt = ", ".join(f"{v}({c})" for v, c in top_vals)
            print(f"    - {hp}: {txt}")

    print("\n[2] dt_over_lambda where UE-proj/BS are closest to UE")
    dt_report = compute_dt_gap_report(cond.rows)
    if not dt_report:
        print("- insufficient data")
    else:
        best_dt = dt_report[0]
        print(
            f"- best dt_over_lambda={best_dt['dt_over_lambda']} "
            f"(combined_gap={best_dt['combined_gap']:.6f}, "
            f"|UE-UEproj|={best_dt['gap_ue_vs_ue_proj']:.6f}, "
            f"|UE-BS|={best_dt['gap_ue_vs_bs']:.6f})"
        )

    print("\n[3] Suggested next search focus (highest sensitivity first)")
    for method in METHOD_ORDER:
        sens = parameter_sensitivity(cond.rows, method)
        print(f"\n- {method} sensitive hyperparams (top 4 by spread):")
        for row in sens[:4]:
            print(
                f"  {row['hyperparam']}: spread={row['spread']:.6f}, "
                f"best={row['best_value']} (mean_rate={row['best_value_mean_rate']:.6f})"
            )

    print("\n[4] Convergence-process summary")
    for method in METHOD_ORDER:
        conv = convergence_summary(cond.per_seed_trials, method)
        if conv is None:
            print(f"- {method}: no per-seed history available")
            continue
        print(
            f"- {method}: early(iter~2)={conv['early_iter2_mean']:.6f}, "
            f"final={conv['final_mean']:.6f}, best={conv['best_mean']:.6f}, "
            f"avg gain={conv['improvement_mean']:.6f}, "
            f"iter_to_90%={conv['iter_to_90pct_mean']:.2f}"
        )


def print_cross_condition_report(cond_a: ConditionData, cond_b: ConditionData) -> None:
    cmp = condition_comparison(cond_a, cond_b)
    print("\n=== Cross-condition comparison ===")
    print("[5] Which condition is better for each algorithm")
    for method in METHOD_ORDER:
        row = cmp["per_method"].get(method)
        if not row:
            print(f"- {method}: insufficient data")
            continue
        print(
            f"- {method}: {row['better_condition']} better "
            f"(A={row['best_rate_a']:.6f}, B={row['best_rate_b']:.6f}, "
            f"delta(B-A)={row['delta_b_minus_a']:.6f})"
        )

    print("\n[6] Best dt_over_lambda by UE-gap criterion in each condition")
    best_a = cmp["dt_gap"]["best_a"]
    best_b = cmp["dt_gap"]["best_b"]
    print(f"- {cond_a.name}: " + (f"dt={best_a['dt_over_lambda']}, combined_gap={best_a['combined_gap']:.6f}" if best_a else "insufficient data"))
    print(f"- {cond_b.name}: " + (f"dt={best_b['dt_over_lambda']}, combined_gap={best_b['combined_gap']:.6f}" if best_b else "insufficient data"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze two sweep_static_tuning JSON outputs.")
    parser.add_argument("json_a", type=Path, nargs="?", default=Path("sweep_static_tuning.json"))
    parser.add_argument("json_b", type=Path, nargs="?", default=Path("sweep_static_tuning_2.json"))
    parser.add_argument("--name-a", type=str, default=None)
    parser.add_argument("--name-b", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--paper-notes", type=Path, default=None, help="optional markdown path for paper-style findings")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.json_a.exists() or not args.json_b.exists():
        missing = [str(p) for p in [args.json_a, args.json_b] if not p.exists()]
        raise FileNotFoundError(
            "Missing JSON file(s): "
            + ", ".join(missing)
            + ". Please place them in repo root or pass explicit paths."
        )

    cond_a = load_condition(args.json_a, args.name_a)
    cond_b = load_condition(args.json_b, args.name_b)

    print("Analyze sweep_static_tuning outputs (primary metric: sum-rate)")
    print_condition_report(cond_a, args.top_k)
    print_condition_report(cond_b, args.top_k)
    print_cross_condition_report(cond_a, cond_b)

    if args.save_json is not None:
        payload = {
            "condition_a": {"name": cond_a.name},
            "condition_b": {"name": cond_b.name},
            "comparison": condition_comparison(cond_a, cond_b),
            "paper_notes": paper_notes(cond_a, cond_b, args.top_k),
        }
        args.save_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\nSaved comparison JSON to: {args.save_json}")

    if args.paper_notes is not None:
        lines = ["# sweep_static_tuning analysis notes", ""] + [f"- {x}" for x in paper_notes(cond_a, cond_b, args.top_k)]
        args.paper_notes.write_text("\n".join(lines))
        print(f"Saved paper notes to: {args.paper_notes}")


if __name__ == "__main__":
    main()
