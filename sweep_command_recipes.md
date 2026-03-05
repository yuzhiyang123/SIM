# Sweep command recipes (low-complexity, high-score focused)

按你的要求：降低复杂度，只扫高分区间。

## 1) BS / BS_proj：局部精扫（小网格）

```bash
python sweep_static_tuning.py \
  --methods bs bs_proj \
  --seeds 42 \
  --iters 12 \
  --ratio-target 1.0 \
  --ratio-smooth 0.5 \
  --lr-scale 2.0 3.0 5.0 \
  --lr-p-phi-ratio 0.09 0.16 0.25 \
  --layers 5 \
  --dt-over-lambda 5.0 10.0 15.0 20.0 \
  --alpha-base 0.03 0.1 0.3 \
  --alpha-target-back 0.0001 0.001 \
  --alpha-exp 0.5 \
  --penalty-init 5.0 10.0 20.0 \
  --flush-every 100 \
  --out results/sweep_bs_local_light_seed42.json
```

## 2) UE / UE_proj：重扫（偏向“更稳、更小步”）

```bash
python sweep_static_tuning.py \
  --methods ue ue_proj \
  --seeds 42 \
  --iters 15 \
  --ratio-target 0.2 0.5 1.0 \
  --ratio-smooth 0.2 0.5 \
  --lr-scale 0.5 1.0 2.0 \
  --lr-p-phi-ratio 0.09 0.16 0.25 0.36 \
  --layers 5 \
  --dt-over-lambda 5.0 10.0 15.0 20.0 \
  --alpha-base 0.01 0.03 0.1 0.3 \
  --alpha-target-back 0.0001 0.001 0.01 \
  --alpha-exp 0.2 0.5 \
  --penalty-init 2.0 5.0 10.0 20.0 \
  --flush-every 100 \
  --out results/sweep_ue_rescan_light_seed42.json
```

## 可选：分析结果

```bash
python analyze_sweep_results.py --in results/sweep_bs_local_light_seed42.json --out-dir results/analysis_bs_local_light
python analyze_sweep_results.py --in results/sweep_ue_rescan_light_seed42.json --out-dir results/analysis_ue_rescan_light
```
