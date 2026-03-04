# Sweep 结果分析报告

## 1) 最优算法系数（按 method + 场景独立）

说明：`layers` 与 `dt_over_lambda` 仅作场景参数；其余系数均作为算法参数独立调优。

- **bs | layers=5, dt_over_lambda=5.0**: 
  final_mean=14.396629, best_mean=14.396629, gap(final)=0.841064, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.09, alpha_base=0.1, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=10.0
- **bs | layers=5, dt_over_lambda=10.0**: 
  final_mean=14.766125, best_mean=14.766125, gap(final)=0.964673, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=20.0
- **bs | layers=5, dt_over_lambda=15.0**: 
  final_mean=12.400926, best_mean=12.400926, gap(final)=0.062323, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.1, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=20.0
- **bs | layers=5, dt_over_lambda=20.0**: 
  final_mean=14.319043, best_mean=14.319043, gap(final)=1.091911, osc=0.875
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.16, alpha_base=0.1, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=5.0
- **bs_proj | layers=5, dt_over_lambda=5.0**: 
  final_mean=14.313649, best_mean=16.100111, gap(final)=0.046989, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.3, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=5.0
- **bs_proj | layers=5, dt_over_lambda=10.0**: 
  final_mean=14.021293, best_mean=14.021293, gap(final)=0.828938, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=10.0
- **bs_proj | layers=5, dt_over_lambda=15.0**: 
  final_mean=11.918172, best_mean=11.918172, gap(final)=0.303137, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=20.0
- **bs_proj | layers=5, dt_over_lambda=20.0**: 
  final_mean=9.254247, best_mean=9.254247, gap(final)=0.501812, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.09, alpha_base=0.1, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=20.0
- **ue | layers=5, dt_over_lambda=5.0**: 
  final_mean=6.015393, best_mean=6.015393, gap(final)=0.000400, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=2.0, lr_p_phi_ratio=0.16, alpha_base=0.3, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=10.0
- **ue | layers=5, dt_over_lambda=10.0**: 
  final_mean=6.817133, best_mean=6.817133, gap(final)=1.171974, osc=0.250
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.25, alpha_base=1, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=50.0
- **ue | layers=5, dt_over_lambda=15.0**: 
  final_mean=5.806404, best_mean=5.806404, gap(final)=0.194745, osc=0.375
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.25, alpha_base=0.3, alpha_target_back=0.0001, alpha_exp=0.5, penalty_init=20.0
- **ue | layers=5, dt_over_lambda=20.0**: 
  final_mean=5.807173, best_mean=5.807173, gap(final)=0.064105, osc=0.625
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.25, alpha_base=0.1, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=50.0
- **ue_proj | layers=5, dt_over_lambda=5.0**: 
  final_mean=5.049462, best_mean=5.049462, gap(final)=0.000335, osc=0.500
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=1.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=10.0
- **ue_proj | layers=5, dt_over_lambda=10.0**: 
  final_mean=4.703738, best_mean=4.703738, gap(final)=0.171510, osc=0.750
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.16, alpha_base=0.03, alpha_target_back=0.01, alpha_exp=0.5, penalty_init=50.0
- **ue_proj | layers=5, dt_over_lambda=15.0**: 
  final_mean=5.418187, best_mean=5.418187, gap(final)=0.367623, osc=0.250
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=5.0
- **ue_proj | layers=5, dt_over_lambda=20.0**: 
  final_mean=4.705240, best_mean=4.705240, gap(final)=0.308126, osc=0.875
  algo_coeffs: ratio_target=1.0, ratio_smooth=0.5, lr_scale=5.0, lr_p_phi_ratio=0.25, alpha_base=0.03, alpha_target_back=0.001, alpha_exp=0.5, penalty_init=50.0

## 2) 收敛性诊断（梯度法）

- **bs | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=20.66%, oscillating=1.56%, degrading=77.78%
- **bs | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=31.25%, oscillating=1.39%, degrading=67.36%
- **bs | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=14.93%, oscillating=23.61%, degrading=61.46%
- **bs | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=10.59%, oscillating=19.44%, degrading=69.97%
- **bs_proj | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=32.12%, oscillating=1.74%, degrading=66.15%
- **bs_proj | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=26.39%, oscillating=1.22%, degrading=72.40%
- **bs_proj | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=12.50%, oscillating=27.78%, degrading=59.72%
- **bs_proj | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=11.98%, oscillating=27.43%, degrading=60.59%
- **ue | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=47.22%, oscillating=0.00%, degrading=52.78%
- **ue | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=42.19%, oscillating=2.08%, degrading=55.73%
- **ue | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=30.73%, oscillating=12.33%, degrading=56.94%
- **ue | layers=5, dt_over_lambda=20.0**: normal=0.00%, fluctuating=37.50%, oscillating=6.08%, degrading=56.42%
- **ue_proj | layers=5, dt_over_lambda=5.0**: normal=0.00%, fluctuating=56.25%, oscillating=1.56%, degrading=42.19%
- **ue_proj | layers=5, dt_over_lambda=10.0**: normal=0.00%, fluctuating=57.12%, oscillating=0.17%, degrading=42.71%
- **ue_proj | layers=5, dt_over_lambda=15.0**: normal=0.00%, fluctuating=51.22%, oscillating=8.16%, degrading=40.62%
- **ue_proj | layers=5, dt_over_lambda=20.0**: normal=0.17%, fluctuating=83.33%, oscillating=1.39%, degrading=15.10%

## 3) 指标解释

- 排序主目标：`final_rate_mean`（最终 sum-rate）。
- 次目标：`best_rate_mean`（峰值 sum-rate）。
- 收敛指标：`non_decrease_ratio`（非下降比例）、`oscillation_ratio`（振荡比例）、`late_slope`（后段斜率）。