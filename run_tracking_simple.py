"""
Channel Tracking Experiment - Single Run (Editable Example)

直接修改下面的“配置区”变量，然后运行本文件即可。
依赖：tracking_utils.py 已实现 lr_P/lr_phi、Stage-1 checkpoint 与 debug 开关。
"""

import json
import numpy as np

from setup import StackSurfaceConfig
from tracking_utils import run_channel_tracking, run_hybrid_tracking

# ===================== 配置区（直接改这里） =====================
MODE = "channel"          # "channel" 或 "hybrid"
T_CHANNEL = 300
SEED = 42
RHO = 0.9999              # 信道相关系数（越接近1越慢变）

# 是否输出每步调试信息（tracking_utils 内部会收集/打印）
DEBUG = True
DEBUG_PRINT = True       # True 则逐步打印；False 仅在返回值中保留 debug_log

# SIM 优化器基础配置（tracking_utils 内部会临时用 lr_P/lr_phi）
BASE_OPTIM = {"name": "momentum", "lr_P": 0.08, "lr_phi": 0.8, "momentum": 0.9}

# --- channel 模式策略（示例：Full-20；如需投影，把 use_projection=True 且设置 update_iters） ---
CHANNEL_STRATEGY = {
    "name": "Full-20",
    "update_iters": 20,
    "use_projection": False,
    "lr_P": 0.8,     # P 的学习率
    "lr_phi": 0.8,   # phi 的学习率
}

# --- hybrid 模式参数（示例） ---
HYBRID_CFG = {
    "proj_iters": 2,
    "full_iters": 20,
    "full_every": 10,   # 每隔 N 次触发一次 full
    "proj_lr_P": 0.2,
    "proj_lr_phi": 0.2,
    "full_lr_P": 0.8,
    "full_lr_phi": 0.8,
}

# 输出文件标签（可留空用策略名）
RUN_TAG = ""   # e.g., "demo1"；留空则用策略名
# ============================================================


def build_params():
    p = StackSurfaceConfig()
    p.rho = RHO
    p.optimizer = BASE_OPTIM
    return p


def main():
    params = build_params()

    if MODE == "channel":
        print("\n>>> Running CHANNEL mode:", CHANNEL_STRATEGY["name"])
        result = run_channel_tracking(
            params,
            CHANNEL_STRATEGY,
            T_channel=T_CHANNEL,
            seed=SEED,
            debug=DEBUG,
            debug_print=DEBUG_PRINT,
        )
        run_name = CHANNEL_STRATEGY["name"]
    elif MODE == "hybrid":
        print("\n>>> Running HYBRID mode")
        result = run_hybrid_tracking(
            params,
            proj_iters=HYBRID_CFG["proj_iters"],
            full_iters=HYBRID_CFG["full_iters"],
            full_every=HYBRID_CFG["full_every"],
            proj_lr_P=HYBRID_CFG["proj_lr_P"],
            proj_lr_phi=HYBRID_CFG["proj_lr_phi"],
            full_lr_P=HYBRID_CFG["full_lr_P"],
            full_lr_phi=HYBRID_CFG["full_lr_phi"],
            T_channel=T_CHANNEL,
            seed=SEED,
            debug=DEBUG,
            debug_print=DEBUG_PRINT,
        )
        run_name = f"Hybrid({HYBRID_CFG['full_every']}:1)"
    else:
        raise ValueError("MODE 必须为 'channel' 或 'hybrid'")

    # 摘要
    print("\nSUMMARY")
    print("-" * 60)
    print(f"  Name: {run_name}")
    print(f"  Avg rate: {result['avg_rate']:.4f} bps/Hz")
    print(f"  Min rate: {result['min_rate']:.4f} bps/Hz")
    print(f"  Std rate: {result['std_rate']:.4f} bps/Hz")
    print(f"  Initial rate: {result['initial_rate']:.4f} bps/Hz")
    print(f"  Total transmissions: {result['total_transmissions']}")
    print("-" * 60)

    # 保存（单文件）
    tag = RUN_TAG or run_name
    safe_tag = (tag.replace(' ', '_').replace('(', '_').replace(')', '_')
                    .replace('=', '_').replace('.', '_').replace(':', '_').replace('/', '_'))

    # JSON 摘要
    single_json = {
        "name": run_name,
        "mode": MODE,
        "metrics": {
            "avg_rate": float(result['avg_rate']),
            "min_rate": float(result['min_rate']),
            "std_rate": float(result['std_rate']),
            "initial_rate": float(result['initial_rate']),
            "total_transmissions": int(result['total_transmissions']),
        }
    }
    with open(f"tracking_single_{safe_tag}.json", "w") as f:
        json.dump(single_json, f, indent=2)
    print(f"[Saved] tracking_single_{safe_tag}.json")

    # NPZ 原始序列
    np.savez_compressed(
        f"tracking_single_{safe_tag}.npz",
        M=params.M,
        L=params.layers,
        N=params.atoms_num,
        rho=params.rho,
        Pt=params.Pt,
        sigma=params.sigma,
        T_channel=T_CHANNEL,
        seed=SEED,
        rates_over_time=np.array(result['rates_over_time']),
        per_user_rates=np.array(result['per_user_rates']),
        avg_rate=result['avg_rate'],
        min_rate=result['min_rate'],
        std_rate=result['std_rate'],
        initial_rate=result['initial_rate'],
        total_transmissions=result['total_transmissions'],
        name=np.array(run_name, dtype=object),
        mode=np.array(MODE, dtype=object),
    )
    print(f"[Saved] tracking_single_{safe_tag}.npz")

    # 如需调试日志保存：
    # if DEBUG and "debug_log" in result:
    #     import jsonlines
    #     with jsonlines.open(f"tracking_debug_{safe_tag}.jsonl", "w") as w:
    #         w.write_all(result["debug_log"])
    #     print(f"[Saved] tracking_debug_{safe_tag}.jsonl")

    print("\nDone.")

if __name__ == "__main__":
    main()
