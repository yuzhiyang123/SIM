# Paper experiments (run + plot)

本目录提供你论文中 5 个小节对应的**运行脚本**和**画图脚本**：

1. Comparison Among Different Methods
2. Effect of Iteration Steps
3. Effect of Background Noise Power
4. Effect of SIM Elements per Layer and Antenna Size
5. Effect of Number of SIM Layers

## 1) 运行实验

```bash
python paper_experiments/run_paper_experiments.py \
  --seeds 42 43 44 \
  --iters 20 \
  --out-dir results/paper_experiments
```

## 2) 画图

```bash
python paper_experiments/plot_paper_experiments.py \
  --in-dir results/paper_experiments
```

图会输出到：
- `results/paper_experiments/figures/exp1_comparison_methods.png`
- `results/paper_experiments/figures/exp2_effect_iteration_steps.png`
- `results/paper_experiments/figures/exp3_effect_background_noise.png`
- `results/paper_experiments/figures/exp4_effect_elements_antenna.png`
- `results/paper_experiments/figures/exp5_effect_number_layers.png`

## 3) 快速手动调参入口

最常调整的参数都在 `run_paper_experiments.py` 的 argparse 默认值里：
- `--seeds`
- `--iters`
- `--step-list`
- `--sigma-back-dbm-list`
- `--atoms-num-list`
- `--antenna-size-list`
- `--layers-list`

方法参数（UE/BS 各自超参）默认在 `DEFAULT_METHOD_PARAMS` 字典中，可直接改，也可以用 `--method-param-json` 覆盖。

## 4) 方法参数覆盖示例

先写一个 JSON（例如 `paper_experiments/method_override.json`）：

```json
{
  "bs": {"lr_scale": 3.0, "penalty_init": 10.0},
  "bs_proj": {"lr_scale": 5.0},
  "ue": {"alpha_base": 0.1},
  "ue_proj": {"alpha_base": 0.03}
}
```

然后运行：

```bash
python paper_experiments/run_paper_experiments.py \
  --seeds 42 43 44 \
  --iters 20 \
  --method-param-json paper_experiments/method_override.json \
  --out-dir results/paper_experiments_override
```


## 5) 你刚刚需要的实验：每种方法取最优配置，50 seeds，10 steps，画4条 step-sumrate 曲线

先确保你已有 `best_by_method_scenario.csv`（例如在 `results/analysis/` 下）。然后运行：

```bash
python paper_experiments/run_best4_step_curve.py   --best-csv results/analysis/best_by_method_scenario.csv   --num-seeds 50   --seed-start 42   --steps 10   --out-dir results/best4_step_curve
```

可选：如果你只想固定某一个场景（比如 `layers=5, dt_over_lambda=10`）下比较四种方法：

```bash
python paper_experiments/run_best4_step_curve.py   --best-csv results/analysis/best_by_method_scenario.csv   --layers 5   --dt-over-lambda 10   --num-seeds 50   --steps 10   --out-dir results/best4_step_curve_l5_dt10
```

输出文件：
- `step_curve_raw.csv`：每个 seed、每个 step 的原始 rate
- `step_curve_summary.csv`：每个方法每个 step 的均值/方差（4条曲线画这个）
- `chosen_best_configs.csv`：本次选用的最优参数
- `step_curve_4methods.png`：自动画图（若环境缺少 matplotlib 会跳过画图，仅保留 CSV）
