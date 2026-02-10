from dataclasses import asdict
import torch

from iter_old import iter_UE_ZF, iter_BS_ZF
from SIM_basis import StackedSurface
from utils import Writer


def main(params, exp_name,
         lr_P=None, lr_phi=None,
         alpha=None,
         use_projection=None,
         use_UE_ZF=None,
         debug=False):
    """
    主函数：支持灵活控制实验参数

    Args:
        params: 配置参数
        exp_name: 实验名称
        lr_P: P的学习率（若为None则使用params中的默认值）
        lr_phi: phi的学习率（若为None则使用params中的默认值）
        alpha: UE_alpha参数（若为None则使用params中的默认值）
        use_projection: 是否使用projection（若为None则使用params中的默认值）
        use_UE_ZF: 是否使用UE_ZF模式（若为None则使用params中的默认值）
        debug: 是否开启调试模式（输出梯度信息）
    """
    params_dict = asdict(params)

    # 覆盖参数
    if lr_P is not None:
        params.optimizer['lr_P'] = lr_P
        params_dict['optimizer']['lr_P'] = lr_P
    if lr_phi is not None:
        params.optimizer['lr_phi'] = lr_phi
        params_dict['optimizer']['lr_phi'] = lr_phi
    if alpha is not None:
        params.UE_alpha = alpha
        params_dict['UE_alpha'] = alpha
    if use_projection is not None:
        params.calc_grad_proj = use_projection
        params_dict['calc_grad_proj'] = use_projection
    if use_UE_ZF is not None:
        params.UE_ZF = use_UE_ZF

    # 创建仿真对象
    sim = StackedSurface(params_dict)

    # 选择迭代函数
    if params.UE_ZF:
        iter_func = iter_UE_ZF
        iter_name = "UE_ZF"
    else:
        iter_func = iter_BS_ZF
        iter_name = "BS_ZF"

    # 确定实验种子列表
    if params.dry_run:
        seed_list = [42]
    else:
        num_exp = params.num_exp
        seed_list = [i for i in range(num_exp)]

    # 打印实验配置
    print("\n" + "=" * 70)
    print(f"实验配置: {exp_name}")
    print("=" * 70)
    print(f"迭代方法:      {iter_name}")
    print(f"优化器:        {params.optimizer['name']}")
    print(f"学习率 lr_P:   {params.optimizer['lr_P']}")
    print(f"学习率 lr_phi: {params.optimizer['lr_phi']}")
    print(f"UE_alpha:      {params.UE_alpha}")
    print(f"Projection:    {params.calc_grad_proj}")
    print(f"迭代次数:      {params.num_iter}")
    print(f"实验次数:      {len(seed_list)}")
    print(f"调试模式:      {debug}")
    print("=" * 70 + "\n")

    writer = Writer(max_iter=params.num_iter + 1, verbose=params.dry_run)

    for seed in seed_list:
        exp(iter_func, sim, writer, params, seed=seed, debug=debug)

    if not params.dry_run:
        writer.to_csv(f"results/{exp_name}.csv", index=False)
        print(f"\n结果已保存到: results/{exp_name}.csv")


def exp(iter_func, sim, writer, params, seed=42, debug=False):
    print("=" * 60)
    print(f"实验开始 [Seed: {seed}]")
    print("=" * 60)

    sim.reset_exp(seed=seed)
    update_layers = list(range(sim.layers+1))
    for i in range(params.num_iter + 1):
        #update_layers = [i % (sim.layers + 1)]
        # 执行一次迭代
        P_grad, all_phi_grads, rate, signal_power, inf_power, MSE2 = \
            iter_func(sim, params.penalty_weight, params.UE_max_power,
                      params.UE_alpha, params.calc_grad_proj, debug=debug)

        # 计算和速率（所有用户的平均速率）
        sum_rate = rate.mean().item()

        # 输出每一步的优化目标和和速率
        print(f"[Iter {i:3d}] 和速率: {sum_rate:.6f} bps/Hz | "
              f"信号功率: {signal_power.mean().item():.6e} | "
              f"干扰功率: {inf_power.mean().item():.6e}")

        # 记录到 writer
        writer.register(iter_id=i, rate=rate, signal_power=signal_power,
                        inf_power=inf_power, loss=MSE2, sum_rate=sum_rate)
        for nn in range(sim.layers):
            if nn not in update_layers:
                all_phi_grads[nn] = torch.zeros_like(all_phi_grads[nn])
        if sim.layers not in update_layers:
            P_grad = torch.zeros_like(P_grad)

        # 优化器步进
        sim.optimizer_step(P_grad, all_phi_grads)

    print("=" * 60)
    print(f"实验结束 [Seed: {seed}] | 最终和速率: {sum_rate:.6f} bps/Hz")
    print("=" * 60 + "\n")


if __name__ == '__main__':
    from setup import StackSurfaceConfig

    params = StackSurfaceConfig()

    # ===== 示例：简单控制参数运行实验 =====

    # 方式1：使用默认参数
    # main(params, 'default')

    # 方式2：自定义学习率
    # main(params, 'lr_test', lr_P=0.1, lr_phi=0.5)

    # 方式3：测试不同alpha值
    # main(params, 'alpha_test', alpha=0.3)

    # 方式4：开启projection
    # main(params, 'projection', use_projection=True)

    # 方式5：使用BS_ZF而非UE_ZF
    # main(params, 'bs_zf_test', use_UE_ZF=False)

    # 方式6：组合参数 + 调试模式
    main(params, 'debug_test',
         lr_P=0.,
         lr_phi=0.1, # 不用proj的时候大约要改成1/10
         alpha=0.05,
         use_projection=False,
         use_UE_ZF=False,
         debug=True)