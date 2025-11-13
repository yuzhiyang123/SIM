# tracking_utils.py 里的 run_tracking（更新版）

import os
import numpy as np
from dataclasses import asdict
from SIM_basis import StackedSurface
from iter_old import iter_UE_ZF  # 已支持 only_eval / debug

def _default_init_ckpt_path(params, seed, ckpt_dir="checkpoints"):
    os.makedirs(ckpt_dir, exist_ok=True)
    return os.path.join(ckpt_dir, f"init_M{params.M}_N{params.atoms_num}_L{params.layers}_seed{seed}.pt")

def run_tracking(params, strategy, T_channel=300, seed=42, init_ckpt_path=None, debug=False):
    """
    统一接口（极简）：
      Freeze:
        {'name':'Freeze', 'policy':'freeze'}
      Full:
        {'name':'Full-20','policy':'full','full':{'iters':20,'lr_P':0.8,'lr_phi':0.8},'update_every':1}
      Projection:
        {'name':'Proj-5','policy':'projection','proj':{'iters':5,'lr_P':0.3,'lr_phi':0.3},'update_every':1}
      Hybrid:
        {'name':'Hybrid(10:1)','policy':'hybrid',
         'full':{'iters':20,'lr_P':0.8,'lr_phi':0.8,'every':10},
         'proj':{'iters':2,'lr_P':0.2,'lr_phi':0.2},
         'update_every':1}
    """
    name = strategy.get('name', 'Unnamed')
    policy = strategy['policy'].lower()
    update_every = max(1, int(strategy.get('update_every', 1)))
    full_cfg = strategy.get('full', {})
    proj_cfg = strategy.get('proj', {})
    full_every = int(full_cfg.get('every', 1))

    print(f"\n== Run: {name} | policy={policy} | update_every={update_every}")
    if policy in ('full','hybrid'):
        print(f"   full: iters={full_cfg.get('iters',0)} lrP={full_cfg.get('lr_P')} lrPhi={full_cfg.get('lr_phi')} every={full_cfg.get('every','-')}")
    if policy in ('projection','hybrid'):
        print(f"   proj: iters={proj_cfg.get('iters',0)} lrP={proj_cfg.get('lr_P')} lrPhi={proj_cfg.get('lr_phi')}")

    # --- init + Stage-1 checkpoint ---
    sim = StackedSurface(asdict(params))
    sim.reset_exp(seed=seed)
    ckpt_path = init_ckpt_path or _default_init_ckpt_path(params, seed)

    if os.path.exists(ckpt_path):
        print(f"[Stage-1] found checkpoint: {ckpt_path} -> load and skip init")
        sim = StackedSurface.load_state(ckpt_path, map_location='cpu')
    else:
        print("[Stage-1] static-channel init: 100 iters")
        for i in range(100):
            # 正常训练步，不打印功率（可以打开 debug 查看）
            P_g, phi_gs, rate, *_ = iter_UE_ZF(
                sim,
                params.penalty_weight, params.UE_max_power, params.UE_alpha,
                calc_grad_proj=False, only_eval=False, debug=False
            )
            if debug and (i % 10 == 0):
                print(f"   init {i:03d}: rate={rate.mean().item():.4f}")
            sim.optimizer_step(P_g, phi_gs)
        sim.save_state(ckpt_path)
        print(f"[Stage-1] saved: {ckpt_path}")

    # baseline（用 only_eval=True，debug 决定是否打印功率摘要）
    _, _, rate0, *_ = iter_UE_ZF(
        sim,
        params.penalty_weight, params.UE_max_power, params.UE_alpha,
        calc_grad_proj=False, only_eval=True, debug=debug
    )
    initial_rate = rate0.mean().item()
    print(f"[Stage-1] initial_rate={initial_rate:.4f} bps/Hz")

    # --- helpers ---
    orig_lr_P = getattr(sim._opt, "lr_P", None)
    orig_lr_phi = getattr(sim._opt, "lr_phi", None)

    def do_steps(n_iters, use_proj, lrP, lrPhi, t_idx):
        """执行一次‘整体优化’（可能含多步），并在 debug 模式打印功率摘要。"""
        nonlocal total_tx
        sim._opt.lr_P = float(lrP)
        sim._opt.lr_phi = float(lrPhi)
        for k in range(int(n_iters)):
            # 更新步：也可以打开 debug，打印功率摘要（来自 iter_UE_ZF）
            P_g, phi_gs, rate, *_ = iter_UE_ZF(
                sim,
                params.penalty_weight, params.UE_max_power, params.UE_alpha,
                calc_grad_proj=use_proj, only_eval=False, debug=debug
            )
            sim.optimizer_step(P_g, phi_gs)
            total_tx += 1

    # --- Phase-2 tracking ---
    print(f"[Stage-2] tracking T={T_channel}")
    rates_over_time, per_user_rates = [], []
    total_tx = 0

    for t in range(T_channel):
        sim.render_G()

        will_update = (policy != 'freeze') and (t % update_every == 0)
        if will_update:
            if policy == 'full':
                do_steps(full_cfg['iters'], False, full_cfg['lr_P'], full_cfg['lr_phi'], t)
            elif policy == 'projection':
                do_steps(proj_cfg['iters'], True, proj_cfg['lr_P'], proj_cfg['lr_phi'], t)
            elif policy == 'hybrid':
                if t % full_every == 0:
                    do_steps(full_cfg['iters'], False, full_cfg['lr_P'], full_cfg['lr_phi'], t)
                else:
                    do_steps(proj_cfg['iters'], True,  proj_cfg['lr_P'],  proj_cfg['lr_phi'],  t)

        # —— 每一步都“仅评估”一次（不更新），且在 debug 时打印功率摘要 ——
        _, _, rate_vec, sigp, infp, _ = iter_UE_ZF(
            sim,
            params.penalty_weight, params.UE_max_power, params.UE_alpha,
            calc_grad_proj=False, only_eval=True, debug=debug
        )
        rates_over_time.append(rate_vec.mean().item())
        per_user_rates.append(rate_vec.detach().cpu().numpy())

        if t % 50 == 0:
            flag = ("FULL" if (will_update and policy=='full') else
                    "PROJ" if (will_update and policy=='projection') else
                    ("FULL" if (will_update and policy=='hybrid' and t % full_every == 0) else
                     "PROJ" if (will_update and policy=='hybrid') else "skip"))
            print(f"   t={t:03d} [{flag}] rate={rates_over_time[-1]:.4f} | total_tx={total_tx}")

    # restore lr（可选）
    if orig_lr_P is not None:  sim._opt.lr_P = orig_lr_P
    if orig_lr_phi is not None: sim._opt.lr_phi = orig_lr_phi

    rates_over_time = np.array(rates_over_time)
    per_user_rates = np.array(per_user_rates)

    print(f"[Done] avg={rates_over_time.mean():.4f} min={rates_over_time.min():.4f} tx={total_tx}")

    return {
        "rates_over_time": rates_over_time,
        "per_user_rates": per_user_rates,
        "total_transmissions": total_tx,
        "avg_rate": rates_over_time.mean(),
        "min_rate": rates_over_time.min(),
        "std_rate": rates_over_time.std(),
        "initial_rate": initial_rate,
        "name": name,
        "policy": policy,
    }
