from dataclasses import asdict

from iter_old import iter_UE_ZF, iter_BS_ZF
from iter import iter_WMSE
from SIM_basis import StackedSurface
from utils import Writer

def main(params, exp_name):
    params_dict = asdict(params)
    sim = StackedSurface(params_dict)
    if params.WMSE:
        iter_func = iter_WMSE
    elif params.UE_ZF:
        iter_func = iter_UE_ZF
    else:
        iter_func = iter_BS_ZF
    if params.dry_run:
        seed_list = [42]
    else:
        num_exp = params.num_exp
        seed_list = [i for i in range(num_exp)]
    writer = Writer(max_iter=params.num_iter+1, verbose=params.dry_run)
    for seed in seed_list:
        exp(iter_func, sim, writer, params, seed=seed)

    if not params.dry_run:
        writer.to_csv(f"results/{exp_name}.csv", index=False)


def exp(iter_func, sim, writer, params, seed=42):
    print("exp started")
    sim.reset_exp(seed=seed)
    for i in range(params.num_iter+1):
        print("iter %d" % i)
        P_grad, all_phi_grads, rate, signal_power, inf_power, MSE2 = \
            iter_func(sim, params.penalty_weight, params.UE_max_power,
                      params.UE_alpha, params.calc_grad_proj)
        # if i == 100:
        #     params.calc_grad_proj = True
        #     sim._opt.lr = sim._opt.lr * 0.2
        #     print('gagre')
        # if i > 99:
        #     print(P_grad, all_phi_grads)

        writer.register(iter_id=i, rate=rate, signal_power=signal_power,
                        inf_power=inf_power, loss=MSE2)
        sim.optimizer_step(P_grad, all_phi_grads)


if __name__ == '__main__':
    from setup import StackSurfaceConfig
    params = StackSurfaceConfig()
    main(params, 'try')
