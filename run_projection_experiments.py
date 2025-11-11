"""
Projection Gradient Experiments for Paper

Generates publication-quality results for Fix1 (filter_signal_first) projection method.

Experiments:
1. Single-step tracking test (after channel change)
2. Fast fading tracking (ρ=0.90)
3. Moderate fading tracking (ρ=0.95)
4. Static channel convergence

Outputs:
- projection_results.npz: Raw data for all experiments
- projection_single_step.png: Single-step comparison
- projection_tracking.png: Tracking curves
- projection_static.png: Static convergence curves
"""

import numpy as np
import torch
from dataclasses import asdict
import matplotlib.pyplot as plt

from SIM_basis import StackedSurface
from setup import StackSurfaceConfig
from iter_old import iter_UE_ZF, calc_rate
from tracking_utils import run_channel_tracking

print("=" * 80)
print("PROJECTION GRADIENT EXPERIMENTS FOR PAPER")
print("=" * 80)

# ============================================================================
# Experiment 1: Single-Step Tracking Test
# ============================================================================
print("\n" + "=" * 80)
print("Experiment 1: Single-Step Tracking (after channel change)")
print("=" * 80)

params = StackSurfaceConfig()
params.rho = 0.998
params.optimizer = {'name': 'momentum', 'lr': 0.8, 'momentum': 0.9}
params_dict = asdict(params)

# Initial optimization
print("\nPhase 1: Initial optimization (100 iters)...")
sim_base = StackedSurface(params_dict)
sim_base.reset_exp(seed=42)

for i in range(100):
    P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
        sim_base, params.penalty_weight, params.UE_max_power,
        params.UE_alpha, calc_grad_proj=False
    )
    sim_base.optimizer_step(P_grad, phi_grads)

print(f"  Converged to: {rate.mean().item():.4f} bps/Hz")

# Single step tests
methods_single = {}

# Freeze
sim_freeze = StackedSurface(params_dict)
sim_freeze.reset_exp(seed=42)
sim_freeze.P.data = sim_base.P.data.clone()
for i, phi in enumerate(sim_base.phis):
    sim_freeze.phis[i].data = phi.data.clone()
sim_freeze.render_G()

rate_freeze, _, _, _ = sim_freeze.forward_transmission(sim_freeze.ref_signal)
rate_freeze, _, _ = calc_rate(rate_freeze, sim_freeze.ref_signal, sim_freeze.sigma)
methods_single['Freeze'] = rate_freeze.mean().item()

# Fix1
sim_fix1 = StackedSurface(params_dict)
sim_fix1.reset_exp(seed=42)
sim_fix1.P.data = sim_base.P.data.clone()
for i, phi in enumerate(sim_base.phis):
    sim_fix1.phis[i].data = phi.data.clone()
sim_fix1.render_G()

P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
    sim_fix1, params.penalty_weight, params.UE_max_power,
    params.UE_alpha,
    calc_grad_proj=True,
    filter_signal_first=True,
    penalty_forward_correction=False
)
sim_fix1.optimizer_step(P_grad, phi_grads)

rate_fix1, _, _, _ = sim_fix1.forward_transmission(sim_fix1.ref_signal)
rate_fix1, _, _ = calc_rate(rate_fix1, sim_fix1.ref_signal, sim_fix1.sigma)
methods_single['Fix1'] = rate_fix1.mean().item()

# Full gradient
sim_full = StackedSurface(params_dict)
sim_full.reset_exp(seed=42)
sim_full.P.data = sim_base.P.data.clone()
for i, phi in enumerate(sim_base.phis):
    sim_full.phis[i].data = phi.data.clone()
sim_full.render_G()

P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
    sim_full, params.penalty_weight, params.UE_max_power,
    params.UE_alpha,
    calc_grad_proj=False
)
sim_full.optimizer_step(P_grad, phi_grads)

rate_full, _, _, _ = sim_full.forward_transmission(sim_full.ref_signal)
rate_full, _, _ = calc_rate(rate_full, sim_full.ref_signal, sim_full.sigma)
methods_single['Full'] = rate_full.mean().item()

print("\nSingle-step results:")
for method, rate in methods_single.items():
    pct = rate / methods_single['Full'] * 100 if method != 'Full' else 100.0
    print(f"  {method:<10} {rate:.4f} bps/Hz ({pct:.1f}% of Full)")

# ============================================================================
# Experiment 2: Fast Fading Tracking (ρ=0.90)
# ============================================================================
print("\n" + "=" * 80)
print("Experiment 2: Fast Fading Tracking (ρ=0.90)")
print("=" * 80)

params_fast = StackSurfaceConfig()
params_fast.rho = 0.90
params_fast.optimizer = {'name': 'momentum', 'lr': 0.8, 'momentum': 0.9}

T_channel = 300
seed = 42

methods_fast = {}

# Freeze
freeze_config = {
    'name': 'Freeze',
    'update_iters': 0,
    'use_projection': False,
    'learning_rate': 0.1,
}
print("\nRunning Freeze...")
result = run_channel_tracking(params_fast, freeze_config, T_channel, seed)
methods_fast['Freeze'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 0,
}

# Fix1
fix1_config = {
    'name': 'Fix1',
    'update_iters': 2,
    'use_projection': True,
    'learning_rate': 0.1,
    'filter_signal_first': True,
    'penalty_forward_correction': False,
}
print("Running Fix1...")
result = run_channel_tracking(params_fast, fix1_config, T_channel, seed)
methods_fast['Fix1'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 600,
}

# Full gradient
full_config = {
    'name': 'Full',
    'update_iters': 10,
    'use_projection': False,
    'learning_rate': 0.1,
}
print("Running Full gradient...")
result = run_channel_tracking(params_fast, full_config, T_channel, seed)
methods_fast['Full'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 3000,
}

print("\nFast fading results (ρ=0.90):")
for method, data in methods_fast.items():
    pct = (data['avg_rate'] / methods_fast['Freeze']['avg_rate'] - 1) * 100
    print(f"  {method:<10} {data['avg_rate']:.4f} bps/Hz ({pct:+.1f}% vs Freeze, {data['total_tx']} TX)")

# ============================================================================
# Experiment 3: Moderate Fading Tracking (ρ=0.95)
# ============================================================================
print("\n" + "=" * 80)
print("Experiment 3: Moderate Fading Tracking (ρ=0.95)")
print("=" * 80)

params_mod = StackSurfaceConfig()
params_mod.rho = 0.95
params_mod.optimizer = {'name': 'momentum', 'lr': 0.8, 'momentum': 0.9}

methods_mod = {}

# Freeze
print("\nRunning Freeze...")
result = run_channel_tracking(params_mod, freeze_config, T_channel, seed)
methods_mod['Freeze'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 0,
}

# Fix1
print("Running Fix1...")
result = run_channel_tracking(params_mod, fix1_config, T_channel, seed)
methods_mod['Fix1'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 600,
}

# Full gradient
print("Running Full gradient...")
result = run_channel_tracking(params_mod, full_config, T_channel, seed)
methods_mod['Full'] = {
    'avg_rate': float(result['avg_rate']),
    'rates': result['rates_over_time'],
    'total_tx': 3000,
}

print("\nModerate fading results (ρ=0.95):")
for method, data in methods_mod.items():
    pct = (data['avg_rate'] / methods_mod['Freeze']['avg_rate'] - 1) * 100
    print(f"  {method:<10} {data['avg_rate']:.4f} bps/Hz ({pct:+.1f}% vs Freeze, {data['total_tx']} TX)")

# ============================================================================
# Experiment 4: Static Channel Convergence
# ============================================================================
print("\n" + "=" * 80)
print("Experiment 4: Static Channel Convergence")
print("=" * 80)

params_static = StackSurfaceConfig()
params_static.optimizer = {'name': 'momentum', 'lr': 0.8, 'momentum': 0.9}
params_dict = asdict(params_static)

num_iter = 100
methods_static = {}

for method_name, kwargs in {
    'No projection': {'calc_grad_proj': False},
    'Fix1': {'calc_grad_proj': True, 'filter_signal_first': True, 'penalty_forward_correction': False},
}.items():
    print(f"\nRunning {method_name}...")

    sim = StackedSurface(params_dict)
    sim.reset_exp(seed=seed)

    rates = []
    for i in range(num_iter):
        P_grad, phi_grads, rate, _, _, _ = iter_UE_ZF(
            sim, params_static.penalty_weight, params_static.UE_max_power,
            params_static.UE_alpha, **kwargs
        )

        avg_rate = rate.mean().item()
        rates.append(avg_rate)

        if i % 20 == 0:
            print(f"  iter {i:3d}: rate = {avg_rate:.4f} bps/Hz")

        sim.optimizer_step(P_grad, phi_grads)

    methods_static[method_name] = {
        'rates': rates,
        'initial': rates[0],
        'final': rates[-1],
    }

print("\nStatic convergence results:")
for method, data in methods_static.items():
    print(f"  {method:<15} Initial: {data['initial']:.4f}  Final: {data['final']:.4f}  Gain: {data['final']-data['initial']:+.4f}")

# ============================================================================
# Save Results
# ============================================================================
print("\n" + "=" * 80)
print("Saving results...")
print("=" * 80)

np.savez_compressed('projection_results.npz',
    # Single-step
    single_freeze=methods_single['Freeze'],
    single_fix1=methods_single['Fix1'],
    single_full=methods_single['Full'],

    # Fast fading (ρ=0.90)
    fast_freeze_avg=methods_fast['Freeze']['avg_rate'],
    fast_freeze_rates=methods_fast['Freeze']['rates'],
    fast_fix1_avg=methods_fast['Fix1']['avg_rate'],
    fast_fix1_rates=methods_fast['Fix1']['rates'],
    fast_full_avg=methods_fast['Full']['avg_rate'],
    fast_full_rates=methods_fast['Full']['rates'],

    # Moderate fading (ρ=0.95)
    mod_freeze_avg=methods_mod['Freeze']['avg_rate'],
    mod_freeze_rates=methods_mod['Freeze']['rates'],
    mod_fix1_avg=methods_mod['Fix1']['avg_rate'],
    mod_fix1_rates=methods_mod['Fix1']['rates'],
    mod_full_avg=methods_mod['Full']['avg_rate'],
    mod_full_rates=methods_mod['Full']['rates'],

    # Static convergence
    static_noproj_rates=methods_static['No projection']['rates'],
    static_fix1_rates=methods_static['Fix1']['rates'],

    # Parameters
    M=params.M,
    L=params.layers,
    N=params.atoms_num,
    T_channel=T_channel,
    seed=seed,
)

print("[Saved] projection_results.npz")

# ============================================================================
# Generate Plots
# ============================================================================
print("\nGenerating plots...")

# Plot 1: Single-step comparison
fig, ax = plt.subplots(1, 1, figsize=(6, 4))
methods = ['Freeze', 'Fix1', 'Full']
rates = [methods_single[m] for m in methods]
colors = ['gray', 'blue', 'green']

bars = ax.bar(methods, rates, color=colors, alpha=0.7)
ax.set_ylabel('Rate (bps/Hz)', fontsize=12)
ax.set_title('Single-Step Tracking Performance', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

# Add percentage labels
for i, (bar, rate) in enumerate(zip(bars, rates)):
    pct = rate / methods_single['Full'] * 100
    label = f'{rate:.2f}\n({pct:.1f}%)'
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            label, ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('projection_single_step.png', dpi=300, bbox_inches='tight')
print("[Saved] projection_single_step.png")

# Plot 2: Tracking comparison (ρ=0.90 and ρ=0.95)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# ρ=0.90
ax1.plot(methods_fast['Freeze']['rates'], label='Freeze', color='gray', linewidth=2)
ax1.plot(methods_fast['Fix1']['rates'], label='Fix1 (600 TX)', color='blue', linewidth=2)
ax1.plot(methods_fast['Full']['rates'], label='Full (3000 TX)', color='green', linewidth=2)
ax1.set_xlabel('Channel Changes', fontsize=11)
ax1.set_ylabel('Rate (bps/Hz)', fontsize=11)
ax1.set_title('Fast Fading Tracking (ρ=0.90)', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)

# ρ=0.95
ax2.plot(methods_mod['Freeze']['rates'], label='Freeze', color='gray', linewidth=2)
ax2.plot(methods_mod['Fix1']['rates'], label='Fix1 (600 TX)', color='blue', linewidth=2)
ax2.plot(methods_mod['Full']['rates'], label='Full (3000 TX)', color='green', linewidth=2)
ax2.set_xlabel('Channel Changes', fontsize=11)
ax2.set_ylabel('Rate (bps/Hz)', fontsize=11)
ax2.set_title('Moderate Fading Tracking (ρ=0.95)', fontsize=12, fontweight='bold')
ax2.legend(loc='best', fontsize=10)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('projection_tracking.png', dpi=300, bbox_inches='tight')
print("[Saved] projection_tracking.png")

# Plot 3: Static convergence
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

ax.plot(methods_static['No projection']['rates'], label='No Projection', color='green', linewidth=2)
ax.plot(methods_static['Fix1']['rates'], label='Fix1 (Projection)', color='blue', linewidth=2)
ax.set_xlabel('Iteration', fontsize=12)
ax.set_ylabel('Rate (bps/Hz)', fontsize=12)
ax.set_title('Static Channel Convergence', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('projection_static.png', dpi=300, bbox_inches='tight')
print("[Saved] projection_static.png")

# ============================================================================
# Summary Table
# ============================================================================
print("\n" + "=" * 80)
print("PAPER RESULTS SUMMARY")
print("=" * 80)

print("\n1. Single-Step Tracking (after channel change):")
print(f"   Freeze:  {methods_single['Freeze']:.4f} bps/Hz")
print(f"   Fix1:    {methods_single['Fix1']:.4f} bps/Hz ({methods_single['Fix1']/methods_single['Full']*100:.1f}% of Full)")
print(f"   Full:    {methods_single['Full']:.4f} bps/Hz")

print("\n2. Fast Fading Tracking (ρ=0.90, 300 channel changes):")
freeze_rate = methods_fast['Freeze']['avg_rate']
print(f"   Freeze:  {freeze_rate:.4f} bps/Hz (0 transmissions)")
print(f"   Fix1:    {methods_fast['Fix1']['avg_rate']:.4f} bps/Hz ({(methods_fast['Fix1']['avg_rate']/freeze_rate-1)*100:+.1f}%, 600 TX)")
print(f"   Full:    {methods_fast['Full']['avg_rate']:.4f} bps/Hz ({(methods_fast['Full']['avg_rate']/freeze_rate-1)*100:+.1f}%, 3000 TX)")

print("\n3. Moderate Fading Tracking (ρ=0.95, 300 channel changes):")
freeze_rate = methods_mod['Freeze']['avg_rate']
print(f"   Freeze:  {freeze_rate:.4f} bps/Hz (0 transmissions)")
print(f"   Fix1:    {methods_mod['Fix1']['avg_rate']:.4f} bps/Hz ({(methods_mod['Fix1']['avg_rate']/freeze_rate-1)*100:+.1f}%, 600 TX)")
print(f"   Full:    {methods_mod['Full']['avg_rate']:.4f} bps/Hz ({(methods_mod['Full']['avg_rate']/freeze_rate-1)*100:+.1f}%, 3000 TX)")

print("\n4. Static Channel Convergence (100 iterations):")
noproj_final = methods_static['No projection']['final']
print(f"   No Projection:  {noproj_final:.4f} bps/Hz")
print(f"   Fix1:           {methods_static['Fix1']['final']:.4f} bps/Hz ({methods_static['Fix1']['final']/noproj_final*100:.1f}% of No Proj)")

print("\n" + "=" * 80)
print("Experiments completed successfully!")
print("=" * 80)
