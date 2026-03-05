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
