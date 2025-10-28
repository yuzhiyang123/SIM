"""
Plotting utilities for channel tracking experiments.

Simple, clear visualization:
1. Average rate vs time (with cost annotation)
2. Per-user rates (fairness check)
"""
import numpy as np
import matplotlib.pyplot as plt


def plot_simple_comparison(results_dict, save_path='channel_tracking_simple.png'):
    """
    Plot tracking results: rate vs time + per-user breakdown.

    Args:
        results_dict: {
            'Freeze': {...},
            'Projection-2': {...},
            'Full-20': {...},
            'Hybrid(10:1)': {...},
        }
    """
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1])

    # ============ Main plot: Average rate vs time ============
    ax_main = fig.add_subplot(gs[0, :])

    colors = {
        'Freeze': '#808080',            # Gray
        'Projection-2 (lr=1.0)': '#2E86DE',  # Blue
        'Projection-5 (lr=0.8)': '#00CEC9',  # Cyan
        'Full-20': '#E74C3C',           # Red
        'Hybrid(10:1)': '#27AE60',      # Green
    }

    linestyles = {
        'Freeze': ':',
        'Projection-2 (lr=1.0)': '-',
        'Projection-5 (lr=0.8)': '--',
        'Full-20': '-',
        'Hybrid(10:1)': '-',
    }

    for name, results in results_dict.items():
        rates = results['rates_over_time']
        tx = results['total_transmissions']
        avg = results['avg_rate']

        label = f"{name} (TX={tx}, avg={avg:.2f})"
        color = colors.get(name, 'black')
        ls = linestyles.get(name, '-')

        ax_main.plot(rates, label=label, color=color,
                    linestyle=ls, linewidth=2.5, alpha=0.85)

    ax_main.set_xlabel('Channel Changes (Time)', fontsize=13, fontweight='bold')
    ax_main.set_ylabel('Average Rate (bps/Hz)', fontsize=13, fontweight='bold')
    ax_main.set_title('Channel Tracking: Performance vs Cost Trade-off',
                     fontsize=15, fontweight='bold')
    ax_main.legend(loc='best', fontsize=10, framealpha=0.95)
    ax_main.grid(True, alpha=0.3, linestyle='--')

    # Add cost annotation box
    cost_text = "Transmission Cost:\n"
    baseline_cost = results_dict.get('Full-20', {}).get('total_transmissions', 1)

    for name, results in results_dict.items():
        tx = results['total_transmissions']
        if baseline_cost > 0:
            pct = 100 * tx / baseline_cost
        else:
            pct = 0 if tx == 0 else 100
        cost_text += f"• {name}: {tx} ({pct:.0f}%)\n"

    ax_main.text(0.98, 0.02,
                cost_text.strip(),
                transform=ax_main.transAxes,
                fontsize=9,
                verticalalignment='bottom',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    # ============ Per-user rates ============
    # Get number of users from first result
    M = list(results_dict.values())[0]['per_user_rates'].shape[1]

    if M == 4:
        # 2x2 grid for 4 users
        axes_user = [
            fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1]),
            fig.add_subplot(gs[2, 0]),
            fig.add_subplot(gs[2, 1]),
        ]
    else:
        # Single row for other cases
        axes_user = [fig.add_subplot(gs[1, i]) for i in range(min(M, 2))]

    for user_idx in range(min(M, 4)):
        ax = axes_user[user_idx]

        for name, results in results_dict.items():
            user_rates = results['per_user_rates'][:, user_idx]
            color = colors.get(name, 'black')
            ls = linestyles.get(name, '-')

            ax.plot(user_rates, label=name, color=color,
                   linestyle=ls, linewidth=1.8, alpha=0.75)

        ax.set_title(f'User {user_idx+1}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Channel Changes', fontsize=10)
        ax.set_ylabel('Rate (bps/Hz)', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Only show legend on last subplot
        if user_idx == M-1 or user_idx == 3:
            ax.legend(fontsize=7, loc='best', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Saved] {save_path}")


def print_summary_table(results_dict):
    """Print summary table of tracking results."""
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"{'Strategy':<30} {'Avg Rate':>10} {'Min Rate':>10} {'Std Rate':>10} {'Total TX':>10}")
    print("-"*80)

    for name, results in results_dict.items():
        print(f"{name:<30} "
              f"{results['avg_rate']:>10.4f} "
              f"{results['min_rate']:>10.4f} "
              f"{results['std_rate']:>10.4f} "
              f"{results['total_transmissions']:>10}")

    print("="*80)


def print_insights(results_dict):
    """Print key insights from results."""
    print("\n" + "="*80)
    print("KEY INSIGHTS")
    print("="*80)

    # Find best performers
    best_rate = max(r['avg_rate'] for r in results_dict.values())
    lowest_cost = min(r['total_transmissions'] for r in results_dict.values()
                     if r['total_transmissions'] > 0)

    # Calculate efficiency
    efficiencies = {}
    for name, results in results_dict.items():
        tx = results['total_transmissions']
        if tx > 0:
            efficiencies[name] = results['avg_rate'] / tx
        else:
            efficiencies[name] = 0

    best_efficiency = max(efficiencies.items(), key=lambda x: x[1])

    print(f"1. Best performance: {best_rate:.4f} bps/Hz")
    print(f"2. Lowest cost: {lowest_cost} transmissions")
    print(f"3. Best efficiency: {best_efficiency[0]} "
          f"({best_efficiency[1]*1000:.2f} bps/Hz per 1000 TX)")

    print("\n4. Performance-Cost Trade-off:")
    for name, results in sorted(results_dict.items(),
                               key=lambda x: x[1]['total_transmissions']):
        tx = results['total_transmissions']
        rate = results['avg_rate']
        if name != 'Freeze':
            print(f"   • {name}: {rate:.4f} bps/Hz @ {tx} TX")

    print("\n5. Recommendations:")
    print("   • Full reopt: Best performance, but 10x cost")
    print("   • Projection: Low cost, moderate performance loss")
    print("   • Hybrid: Balanced trade-off for most scenarios")
    print("   • Choice depends on: mobility speed, power budget, QoS requirement")

    print("="*80)
