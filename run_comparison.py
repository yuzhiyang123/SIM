"""
Convergence comparison: SIM methods vs Baseline precoding

Experiments:
1. Static channel: Compare convergence speed
2. Time-varying channel: Compare tracking ability (key advantage of SIM!)

Methods compared:
- UE-ZF (physical gradient)
- BS-ZF (physical gradient, 2x transmissions)
- UE-ZF with projection (constrained gradient)
- MRT baseline (no optimization)
- ZF baseline (no optimization)
- MMSE baseline (no optimization)
"""
import numpy as np
import torch
from dataclasses import asdict
import matplotlib.pyplot as plt

from SIM_basis import StackedSurface
from setup import StackSurfaceConfig
from iter_old import iter_UE_ZF, iter_BS_ZF
from baseline import iter_baseline


def run_static_channel_experiment(params, num_iter=100, seed=42):
    """
    Experiment 1: Static channel convergence comparison.

    This shows how fast different methods converge from random initialization.
    Baseline methods don't optimize, so their performance is flat.
    """
    print("=" * 70)
    print("EXPERIMENT 1: Static Channel Convergence")
    print("=" * 70)

    methods = {
        'UE-ZF': (iter_UE_ZF, {'calc_grad_proj': False, 'debug': True}),
        'UE-ZF (proj)': (iter_UE_ZF, {'calc_grad_proj': True, 'debug': True}),
        #'BS-ZF': (iter_BS_ZF, {'calc_grad_proj': False, 'debug': True}),
        # 'MRT': (lambda sim, *args, **kw: iter_baseline(sim, 'MRT'), {}),
        # 'ZF': (lambda sim, *args, **kw: iter_baseline(sim, 'ZF'), {}),
        # 'MMSE': (lambda sim, *args, **kw: iter_baseline(sim, 'MMSE'), {}),
    }

    results = {}

    for method_name, (iter_func, extra_args) in methods.items():
        print(f"\nRunning {method_name}...")

        # Create fresh simulation
        params_dict = asdict(params)
        sim = StackedSurface(params_dict)
        sim.reset_exp(seed=seed)

        rates = []

        for i in range(num_iter):
            # Run one iteration
            P_grad, phi_grads, rate, sig_pow, inf_pow, _ = iter_func(
                sim, params.penalty_weight, params.UE_max_power,
                params.UE_alpha, **extra_args
            )

            avg_rate = rate.mean().item()
            rates.append(avg_rate)

            if i % 20 == 0:
                print(f"  iter {i:3d}: rate = {avg_rate:.4f} bps/Hz")

            # Update parameters (baseline methods return zero gradients)
            sim.optimizer_step(P_grad, phi_grads)

        results[method_name] = rates
        print(f"  Final: {rates[0]:.4f} -> {rates[-1]:.4f} bps/Hz")

    return results


def run_timevarying_channel_experiment(params, num_iter=200, channel_update_interval=10, seed=42):
    """
    Experiment 2: Time-varying channel tracking.

    Key experiment! This demonstrates the main advantage of SIM:
    - Physical gradient adapts automatically without re-estimation
    - Baseline methods need periodic channel re-estimation (expensive!)

    We update the channel every `channel_update_interval` iterations.
    """
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Time-Varying Channel Tracking")
    print("=" * 70)
    print(f"Channel update interval: {channel_update_interval} iterations")
    print(f"Channel correlation: rho = {params.rho}")

    methods = {
        'UE-ZF': (iter_UE_ZF, {'calc_grad_proj': False}),
        'UE-ZF (proj)': (iter_UE_ZF, {'calc_grad_proj': True}),
        'BS-ZF': (iter_BS_ZF, {'calc_grad_proj': False}),
        # Baseline: re-estimate channel every update interval
        'ZF (re-est)': (lambda sim, *args, **kw: iter_baseline(sim, 'ZF'), {}),
        'MMSE (re-est)': (lambda sim, *args, **kw: iter_baseline(sim, 'MMSE'), {}),
    }

    results = {}

    for method_name, (iter_func, extra_args) in methods.items():
        print(f"\nRunning {method_name}...")

        # Create fresh simulation with time-varying channel
        params_dict = asdict(params)
        sim = StackedSurface(params_dict)
        sim.reset_exp(seed=seed)

        rates = []

        for i in range(num_iter):
            # Update channel periodically
            if i > 0 and i % channel_update_interval == 0:
                sim.render_G()  # Time-varying channel update
                print(f"  [iter {i}] Channel updated!")

            # Run one iteration
            P_grad, phi_grads, rate, sig_pow, inf_pow, _ = iter_func(
                sim, params.penalty_weight, params.UE_max_power,
                params.UE_alpha, **extra_args
            )

            avg_rate = rate.mean().item()
            rates.append(avg_rate)

            if i % 40 == 0:
                print(f"  iter {i:3d}: rate = {avg_rate:.4f} bps/Hz")

            # SIM methods: adapt automatically via gradient
            # Baseline methods: in practice would need to re-estimate H (expensive!)
            sim.optimizer_step(P_grad, phi_grads)

        results[method_name] = rates
        print(f"  Average rate: {np.mean(rates):.4f} bps/Hz")

    return results


def plot_results(static_results, timevarying_results, save_path='convergence_comparison.png'):
    """Plot convergence curves for both experiments."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Experiment 1: Static channel
    ax1.set_title('Static Channel Convergence', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Average Rate (bps/Hz)')
    ax1.grid(True, alpha=0.3)

    colors = {'UE-ZF': 'blue', 'UE-ZF (proj)': 'cyan', 'BS-ZF': 'green',
              'MRT': 'gray', 'ZF': 'orange', 'MMSE': 'red', 'ZF (re-est)': 'orange', 'MMSE (re-est)': 'red'}
    styles = {'UE-ZF': '-', 'UE-ZF (proj)': '--', 'BS-ZF': '-.',
              'MRT': ':', 'ZF': ':', 'MMSE': ':', 'ZF (re-est)': '--', 'MMSE (re-est)': '--'}

    for method, rates in static_results.items():
        ax1.plot(rates, label=method, color=colors.get(method, 'black'),
                linestyle=styles.get(method, '-'), linewidth=2)

    ax1.legend(loc='lower right')

    # Experiment 2: Time-varying channel
    ax2.set_title('Time-Varying Channel Tracking', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Average Rate (bps/Hz)')
    ax2.grid(True, alpha=0.3)

    for method, rates in timevarying_results.items():
        ax2.plot(rates, label=method, color=colors.get(method, 'black'),
                linestyle=styles.get(method, '-'), linewidth=2)

    ax2.legend(loc='best')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Saved] {save_path}")
    # plt.show()


def print_summary_table(static_results, timevarying_results):
    """Print summary table of results."""
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)

    print("\nStatic Channel:")
    print(f"{'Method':<20} {'Initial':>10} {'Final':>10} {'Gain':>10}")
    print("-" * 52)
    for method, rates in static_results.items():
        initial = rates[0]
        final = rates[-1]
        gain = final - initial
        print(f"{method:<20} {initial:>10.4f} {final:>10.4f} {gain:>10.4f}")

    print("\nTime-Varying Channel:")
    print(f"{'Method':<20} {'Avg Rate':>10} {'Std Dev':>10}")
    print("-" * 42)
    for method, rates in timevarying_results.items():
        avg = np.mean(rates[50:])  # Skip initial convergence
        std = np.std(rates[50:])
        print(f"{method:<20} {avg:>10.4f} {std:>10.4f}")


if __name__ == '__main__':
    # Setup parameters
    params = StackSurfaceConfig()
    # params.optimizer = {'name': 'momentum', 'lr_phi': 1000000, 'lr_P': 0.0, 'momentum': 0.9}
    params.optimizer = {'name': 'sgd', 'lr_phi': 5, 'lr_P': 0.0}
    params.rho = 0.95  # Channel correlation for time-varying experiment

    print("Configuration:")
    print(f"  M = {params.M} users")
    print(f"  L = {params.layers} layers")
    print(f"  N = {params.atoms_num} meta-atoms per layer")
    print(f"  Optimizer: {params.optimizer}")
    print(f"  Channel correlation: rho = {params.rho}")

    # Run experiments
    static_results = run_static_channel_experiment(params, num_iter=10, seed=42)
    # timevarying_results = run_timevarying_channel_experiment(
    #     params, num_iter=200, channel_update_interval=20, seed=42
    # )

    # Generate plots
    plot_results(static_results, timevarying_results)

    # Print summary
    print_summary_table(static_results, timevarying_results)

    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("1. Static channel: SIM methods converge to higher rates than baselines")
    print("2. Time-varying channel: SIM adapts automatically via physical gradient")
    print("3. Baseline methods would need periodic re-estimation (expensive!)")
    print("4. Projected gradient trades off performance for hardware feasibility")
    print("=" * 70)

    # Save raw data to .npz for incremental plotting
    npz_data = {
        # Global parameters
        'M': params.M,
        'L': params.layers,
        'N': params.atoms_num,
        'rho': params.rho,
        'Pt': params.Pt,
        'sigma': params.sigma,
        'num_iter_static': 100,
        'num_iter_timevarying': 200,
        'channel_update_interval': 20,
        'seed': 42,
    }

    # Save static channel results
    for method, rates in static_results.items():
        safe_name = method.replace(' ', '_').replace('(', '_').replace(')', '_')
        npz_data[f'static__{safe_name}'] = np.array(rates)

    # Save time-varying channel results
    for method, rates in timevarying_results.items():
        safe_name = method.replace(' ', '_').replace('(', '_').replace(')', '_')
        npz_data[f'timevarying__{safe_name}'] = np.array(rates)

    np.savez_compressed('convergence_results.npz', **npz_data)
    print("\n[Saved] convergence_results.npz (raw data + parameters)")
