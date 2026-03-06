# Sweep 结果分析报告

## 1) 最优算法系数（按 method + 场景独立）

说明：`layers` 与 `dt_over_lambda` 仅作场景参数；其余系数均作为算法参数独立调优。

- **bs | layers=5, dt_over_lambda=5.0**: 
  final_mean=13.362433, best_mean=13.362433, gap(final)=0.054750, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=10.0
- **bs | layers=5, dt_over_lambda=10.0**: 
  final_mean=13.801452, best_mean=13.801452, gap(final)=0.600458, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=50.0
- **bs | layers=5, dt_over_lambda=15.0**: 
  final_mean=13.327649, best_mean=13.327649, gap(final)=0.972136, osc=0.600
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=3.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=10.0
- **bs | layers=5, dt_over_lambda=20.0**: 
  final_mean=12.220538, best_mean=12.220538, gap(final)=0.414013, osc=0.625
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.09, alpha_base=0.03, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=10.0
- **bs_proj | layers=5, dt_over_lambda=5.0**: 
  final_mean=14.266660, best_mean=14.266660, gap(final)=0.316758, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=20.0
- **bs_proj | layers=5, dt_over_lambda=10.0**: 
  final_mean=13.204938, best_mean=13.204938, gap(final)=0.012583, osc=0.600
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=3.0, lr_p_phi_ratio=0.09, alpha_base=0.03, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=10.0
- **bs_proj | layers=5, dt_over_lambda=15.0**: 
  final_mean=11.305518, best_mean=11.305518, gap(final)=0.506708, osc=0.600
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=3.0, lr_p_phi_ratio=0.09, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=5.0
- **bs_proj | layers=5, dt_over_lambda=20.0**: 
  final_mean=8.752435, best_mean=8.787741, gap(final)=0.061544, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=50.0
- **ue | layers=5, dt_over_lambda=5.0**: 
  final_mean=6.015393, best_mean=6.015393, gap(final)=0.000400, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.3, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=10.0
- **ue | layers=5, dt_over_lambda=10.0**: 
  final_mean=8.342178, best_mean=8.342178, gap(final)=1.525045, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.2, lr_scale=1.0, lr_p_phi_ratio=0.36, alpha_base=0.1, alpha_target_back=0.001, alpha_exp=0.2, penalty_init=5.0
- **ue | layers=5, dt_over_lambda=15.0**: 
  final_mean=8.069269, best_mean=8.069269, gap(final)=0.784437, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=0.5, lr_p_phi_ratio=0.36, alpha_base=0.1, alpha_target_back=0.001, alpha_exp=0.2, penalty_init=2.0
- **ue | layers=5, dt_over_lambda=20.0**: 
  final_mean=8.334579, best_mean=8.334579, gap(final)=0.764570, osc=0.625
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.2, lr_scale=1.0, lr_p_phi_ratio=0.36, alpha_base=0.03, alpha_target_back=0.0001, alpha_exp=0.2, penalty_init=5.0
- **ue_proj | layers=5, dt_over_lambda=5.0**: 
  final_mean=5.512701, best_mean=5.512701, gap(final)=0.133337, osc=0.500
  algo_coeffs: ratio_target=0.2, ratio_smooth=0.2, lr_scale=0.5, lr_p_phi_ratio=0.16, alpha_base=0.1, alpha_target_back=0.0001, alpha_exp=0.2, penalty_init=5.0
- **ue_proj | layers=5, dt_over_lambda=10.0**: 
  final_mean=5.637249, best_mean=5.637249, gap(final)=0.174434, osc=0.500
  algo_coeffs: ratio_target=0.2, ratio_smooth=0.2, lr_scale=1.0, lr_p_phi_ratio=0.36, alpha_base=0.1, alpha_target_back=0.0001, alpha_exp=0.2, penalty_init=5.0
- **ue_proj | layers=5, dt_over_lambda=15.0**: 
  final_mean=5.769476, best_mean=5.769476, gap(final)=0.302734, osc=0.750
  algo_coeffs: ratio_target=0.2, ratio_smooth=0.2, lr_scale=1.0, lr_p_phi_ratio=0.36, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=5.0
- **ue_proj | layers=5, dt_over_lambda=20.0**: 
  final_mean=5.120413, best_mean=5.120413, gap(final)=0.267933, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.36, alpha_base=0.03, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=5.0

## 2) 收敛性诊断（梯度法）

- **bs | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=18.56%, oscillating=1.63%, degrading=79.81%
- **bs | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=30.49%, oscillating=1.22%, degrading=68.29%
- **bs | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=15.04%, oscillating=22.76%, degrading=62.20%
- **bs | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=10.70%, oscillating=19.11%, degrading=70.19%
- **bs_proj | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=28.46%, oscillating=1.63%, degrading=69.92%
- **bs_proj | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=23.44%, oscillating=1.22%, degrading=75.34%
- **bs_proj | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=13.82%, oscillating=27.37%, degrading=58.81%
- **bs_proj | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=12.47%, oscillating=24.93%, degrading=62.60%
- **ue | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=55.07%, oscillating=0.00%, degrading=44.93%
- **ue | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=47.22%, oscillating=0.69%, degrading=52.08%
- **ue | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=48.72%, oscillating=5.88%, degrading=45.41%
- **ue | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=45.62%, oscillating=2.67%, degrading=51.71%
- **ue_proj | layers=5, dt_over_lambda=5.0**: normal=0.37%, fluctuating=66.93%, oscillating=0.53%, degrading=32.16%
- **ue_proj | layers=5, dt_over_lambda=10.0**: normal=0.11%, fluctuating=57.69%, oscillating=0.05%, degrading=42.15%
- **ue_proj | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=42.90%, oscillating=4.33%, degrading=52.78%
- **ue_proj | layers=5, dt_over_lambda=20.0**: normal=0.16%, fluctuating=86.43%, oscillating=0.48%, degrading=12.93%

## 3) 指标解释

- 排序主目标：`final_rate_mean`（最终 sum-rate）。
- 次目标：`best_rate_mean`（峰值 sum-rate）。
- 收敛指标：`non_decrease_ratio`（非下降比例）、`oscillation_ratio`（振荡比例）、`late_slope`（后段斜率）。