"""
Channel tracking utility functions.

Key concepts:
- Outer loop: Channel evolution (time passing, T_channel iterations)
- Inner loop: Algorithm response (n_update steps, fewer is better for cost)
- Trade-off: More update steps = better performance but higher cost
"""
import numpy as np
import torch
from dataclasses import asdict

from SIM_basis import StackedSurface
from iter_old import iter_UE_ZF


def evaluate_current_rate(sim):
    """Evaluate current rate without updating (uses same logic as iter_UE_ZF)."""
    from iter import calc_rate

    clean_outputs, noisy_outputs, _, _ = sim.forward_transmission(sim.ref_signal)
    rate, _, _ = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)

    return rate


def run_channel_tracking(params, strategy_config, T_channel=300, seed=42, reset_momentum=False):
    """
    Run channel tracking experiment.

    Args:
        params: StackSurfaceConfig instance
        strategy_config: {
            'name': 'Projection-2',
            'update_iters': 2,        # Inner loop iterations per channel change
            'use_projection': True,
            'learning_rate': 1.0,     # Aggressive for projection, conservative for full
            'penalty_forward_correction': False,  # Fix2: move penalty to forward correction
            'filter_signal_first': False,         # Fix1: filter signal before gradient
        }
        T_channel: Number of channel changes (outer loop)
        seed: Random seed
        reset_momentum: If True, reset optimizer momentum state after each channel change

    Returns:
        {
            'rates_over_time': (T_channel,) average rate at each time
            'per_user_rates': (T_channel, M) per-user rates
            'total_transmissions': Total number of transmissions (cost)
            'avg_rate': Average rate over tracking phase
            'min_rate': Minimum rate (robustness)
            'std_rate': Standard deviation (stability)
        }
    """
    print(f"\nRunning: {strategy_config['name']}")
    print(f"  update_iters: {strategy_config['update_iters']}")
    print(f"  use_projection: {strategy_config['use_projection']}")
    print(f"  learning_rate: {strategy_config.get('learning_rate', 0.8)}")
    print(f"  penalty_forward_correction: {strategy_config.get('penalty_forward_correction', False)}")
    print(f"  filter_signal_first: {strategy_config.get('filter_signal_first', False)}")
    print(f"  reset_momentum: {reset_momentum}")

    # Initialize simulation
    params_dict = asdict(params)
    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    # Phase 1: Initial optimization (static channel)
    print("  Phase 1: Initial optimization (100 iters, static channel)...")
    for i in range(100):
        P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
            sim,
            params.penalty_weight,
            params.UE_max_power,
            params.UE_alpha,
            calc_grad_proj=False  # Use full gradient for initialization
        )
        if i % 20 == 0:
            print(f"    Phase 1 iter {i}: rate from iter_UE_ZF = {rate.mean().item():.4f} bps/Hz")
        sim.optimizer_step(P_grad, phi_grads)

    initial_rate = evaluate_current_rate(sim).mean().item()
    print(f"  Initial rate after Phase 1: {initial_rate:.4f} bps/Hz")

    # Phase 2: Tracking (time-varying channel)
    print(f"  Phase 2: Tracking {T_channel} channel changes...")
    rates_over_time = []       # (T_channel,) average rate
    per_user_rates = []        # (T_channel, M) per-user rates
    total_transmissions = 0

    n_iters = strategy_config.get('update_iters', 0)
    use_proj = strategy_config.get('use_projection', False)
    lr = strategy_config.get('learning_rate', 0.8)
    penalty_forward = strategy_config.get('penalty_forward_correction', False)
    filter_first = strategy_config.get('filter_signal_first', False)

    # Store original learning rate
    original_lr = sim._opt.lr

    for t in range(T_channel):
        # Channel changes (outer loop)
        sim.render_G()

        # Reset momentum state if requested (clear history from previous channel)
        if reset_momentum and hasattr(sim._opt, 'vphis'):
            sim._opt.init_state(sim)

        # Algorithm response (inner loop)
        if n_iters > 0:
            # Temporarily set learning rate
            sim._opt.lr = lr

            for _ in range(n_iters):
                P_grad, phi_grads, _, _, _, _ = iter_UE_ZF(
                    sim,
                    params.penalty_weight,
                    params.UE_max_power,
                    params.UE_alpha,
                    calc_grad_proj=use_proj,
                    filter_signal_first=filter_first,
                    penalty_forward_correction=penalty_forward
                )
                sim.optimizer_step(P_grad, phi_grads)
                total_transmissions += 1

            # Restore original learning rate
            sim._opt.lr = original_lr

        # Evaluate current performance
        rate_vec = evaluate_current_rate(sim)
        rates_over_time.append(rate_vec.mean().item())
        per_user_rates.append(rate_vec.cpu().numpy())

        if t % 50 == 0:
            print(f"    t={t:3d}: rate={rates_over_time[-1]:.4f} bps/Hz, "
                  f"total_tx={total_transmissions}")

    rates_over_time = np.array(rates_over_time)
    per_user_rates = np.array(per_user_rates)  # (T, M)

    print(f"  Completed!")
    print(f"  Average rate: {rates_over_time.mean():.4f} bps/Hz")
    print(f"  Min rate: {rates_over_time.min():.4f} bps/Hz")
    print(f"  Total transmissions: {total_transmissions}")

    return {
        'rates_over_time': rates_over_time,
        'per_user_rates': per_user_rates,
        'total_transmissions': total_transmissions,
        'avg_rate': rates_over_time.mean(),
        'min_rate': rates_over_time.min(),
        'std_rate': rates_over_time.std(),
        'initial_rate': initial_rate,
    }


def run_hybrid_tracking(params, proj_iters, full_iters, full_every,
                       proj_lr=1.0, full_lr=0.8, T_channel=300, seed=42, reset_momentum=False):
    """
    Run hybrid tracking strategy.

    Combines frequent projection updates with periodic full reoptimization.

    Args:
        params: StackSurfaceConfig instance
        proj_iters: Number of projection gradient steps per update
        full_iters: Number of full gradient steps per reoptimization
        full_every: Perform full reopt every N channel changes
        proj_lr: Learning rate for projection (aggressive)
        full_lr: Learning rate for full reopt (conservative)
        T_channel: Number of channel changes
        seed: Random seed
        reset_momentum: If True, reset optimizer momentum state after each channel change
    """
    print(f"\nRunning: Hybrid({full_every}:1)")
    print(f"  Projection: {proj_iters} iters, lr={proj_lr}")
    print(f"  Full reopt: {full_iters} iters every {full_every} changes, lr={full_lr}")
    print(f"  reset_momentum: {reset_momentum}")

    # Initialize simulation
    params_dict = asdict(params)
    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    # Phase 1: Initial optimization
    print("  Phase 1: Initial optimization (100 iters, static channel)...")
    for i in range(100):
        P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
            sim,
            params.penalty_weight,
            params.UE_max_power,
            params.UE_alpha,
            calc_grad_proj=False
        )
        if i % 20 == 0:
            print(f"    Phase 1 iter {i}: rate from iter_UE_ZF = {rate.mean().item():.4f} bps/Hz")
        sim.optimizer_step(P_grad, phi_grads)

    initial_rate = evaluate_current_rate(sim).mean().item()
    print(f"  Initial rate after Phase 1: {initial_rate:.4f} bps/Hz")

    # Phase 2: Hybrid tracking
    print(f"  Phase 2: Hybrid tracking {T_channel} channel changes...")
    rates_over_time = []
    per_user_rates = []
    total_transmissions = 0

    original_lr = sim._opt.lr

    for t in range(T_channel):
        # Channel changes
        sim.render_G()

        # Reset momentum state if requested
        if reset_momentum and hasattr(sim._opt, 'vphis'):
            sim._opt.init_state(sim)

        # Decide strategy
        if t % full_every == 0:
            # Full reoptimization
            sim._opt.lr = full_lr

            for _ in range(full_iters):
                P_grad, phi_grads, _, _, _, _ = iter_UE_ZF(
                    sim,
                    params.penalty_weight,
                    params.UE_max_power,
                    params.UE_alpha,
                    calc_grad_proj=False
                )
                sim.optimizer_step(P_grad, phi_grads)
                total_transmissions += 1
        else:
            # Projection update
            sim._opt.lr = proj_lr

            for _ in range(proj_iters):
                P_grad, phi_grads, _, _, _, _ = iter_UE_ZF(
                    sim,
                    params.penalty_weight,
                    params.UE_max_power,
                    params.UE_alpha,
                    calc_grad_proj=True
                )
                sim.optimizer_step(P_grad, phi_grads)
                total_transmissions += 1

        sim._opt.lr = original_lr

        # Evaluate
        rate_vec = evaluate_current_rate(sim)
        rates_over_time.append(rate_vec.mean().item())
        per_user_rates.append(rate_vec.cpu().numpy())

        if t % 50 == 0:
            mode = "FULL" if t % full_every == 0 else "proj"
            print(f"    t={t:3d} [{mode}]: rate={rates_over_time[-1]:.4f} bps/Hz, "
                  f"total_tx={total_transmissions}")

    rates_over_time = np.array(rates_over_time)
    per_user_rates = np.array(per_user_rates)

    print(f"  Completed!")
    print(f"  Average rate: {rates_over_time.mean():.4f} bps/Hz")
    print(f"  Min rate: {rates_over_time.min():.4f} bps/Hz")
    print(f"  Total transmissions: {total_transmissions}")

    return {
        'rates_over_time': rates_over_time,
        'per_user_rates': per_user_rates,
        'total_transmissions': total_transmissions,
        'avg_rate': rates_over_time.mean(),
        'min_rate': rates_over_time.min(),
        'std_rate': rates_over_time.std(),
        'initial_rate': initial_rate,
    }
