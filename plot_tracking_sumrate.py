"""
Plot tracking results using SUM RATE (compatible with old_code style)

This plots sum of all users' rates instead of average per-user rate.
Y-axis: "Sum rate (bps/Hz)" = sum of M users' rates
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_sumrate_comparison(results_dict, save_path='channel_tracking_sumrate.png'):
    """
    Plot tracking results using SUM RATE metric.
    
    Args:
        results_dict: Dictionary of results from tracking experiments
                     Each entry should have 'per_user_rates' (T, M) array
        save_path: Output filename
    """
    # Create figure with 5 subplots: 1 main + 4 per-user
    fig = plt.figure(figsize=(14, 10))
    
    # Main plot (top, spanning full width)
    ax_main = plt.subplot2grid((3, 2), (0, 0), colspan=2)
    
    # Per-user subplots (bottom, 2x2 grid)
    ax_users = [
        plt.subplot2grid((3, 2), (1, 0)),
        plt.subplot2grid((3, 2), (1, 1)),
        plt.subplot2grid((3, 2), (2, 0)),
        plt.subplot2grid((3, 2), (2, 1)),
    ]
    
    # Get M from first result
    M = list(results_dict.values())[0]['per_user_rates'].shape[1]
    
    # Color and style mapping
    colors = {
        'Freeze': 'gray',
        'Projection-2 (lr=1.0)': 'blue',
        'Projection-5 (lr=0.8)': 'cyan',
        'Full-20': 'red',
        'Hybrid(10:1)': 'green',
    }
    linestyles = {
        'Freeze': ':',
        'Projection-2 (lr=1.0)': '-',
        'Projection-5 (lr=0.8)': '--',
        'Full-20': '-',
        'Hybrid(10:1)': '-',
    }
    
    # Prepare cost annotation text
    cost_text = "Transmission Cost:\n"
    
    # Main plot: Sum rate over time
    for name, results in results_dict.items():
        per_user_rates = results['per_user_rates']
        
        # Calculate sum rate (sum across users)
        sum_rates = per_user_rates.sum(axis=1)
        
        color = colors.get(name, 'black')
        linestyle = linestyles.get(name, '-')
        
        # Plot sum rate
        ax_main.plot(
            sum_rates,
            label=f"{name} (TX={results['total_transmissions']}, avg={sum_rates.mean():.2f})",
            color=color,
            linestyle=linestyle,
            alpha=0.7,
            linewidth=1.5
        )
        
        # Accumulate cost info
        tx_count = results['total_transmissions']
        tx_pct = int(tx_count / 60) if tx_count > 0 else 0
        cost_text += f"• {name}: {tx_count} ({tx_pct}%)\n"
        
        # Plot individual users in subplots
        for user_idx in range(M):
            user_rates = per_user_rates[:, user_idx]
            ax_users[user_idx].plot(
                user_rates,
                label=name,
                color=color,
                linestyle=linestyle,
                alpha=0.6,
                linewidth=1.0
            )
    
    # Configure main plot
    ax_main.set_xlabel('Channel Changes (Time)', fontsize=11)
    ax_main.set_ylabel('Sum Rate (bps/Hz)', fontsize=11, fontweight='bold')
    ax_main.set_title('Channel Tracking: Sum Rate Performance vs Cost Trade-off', fontsize=13, fontweight='bold')
    ax_main.legend(loc='upper right', fontsize=9)
    ax_main.grid(True, alpha=0.3)
    
    # Add cost annotation box
    ax_main.text(
        0.98, 0.02, cost_text.strip(),
        transform=ax_main.transAxes,
        fontsize=8,
        verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )
    
    # Configure per-user subplots
    for user_idx, ax in enumerate(ax_users):
        ax.set_xlabel('Channel Changes (Time)', fontsize=9)
        ax.set_ylabel('Rate (bps/Hz)', fontsize=9)
        ax.set_title(f'User {user_idx + 1}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if user_idx == 3:  # Only show legend on last subplot
            ax.legend(loc='upper right', fontsize=7)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n[Saved] {save_path}")
    plt.close()


def print_sumrate_summary(results):
    """Print summary statistics using sum rate"""
    print("\n" + "="*80)
    print("SUMMARY TABLE (SUM RATE)")
    print("="*80)
    print(f"{'Strategy':<30} {'Avg Sum Rate':>12} {'Min Sum Rate':>12} {'Total TX':>10}")
    print("-" * 80)
    
    for name, res in results.items():
        per_user = res['per_user_rates']
        sum_rates = per_user.sum(axis=1)
        
        avg_sum = sum_rates.mean()
        min_sum = sum_rates.min()
        tx = res['total_transmissions']
        
        print(f"{name:<30} {avg_sum:>12.4f} {min_sum:>12.4f} {tx:>10}")
    
    print("="*80)


if __name__ == '__main__':
    # Test loading from NPZ and plotting
    import numpy as np
    from plot_from_npz import load_tracking_results
    
    params, results = load_tracking_results('tracking_results.npz')
    plot_sumrate_comparison(results, 'channel_tracking_sumrate.png')
    print_sumrate_summary(results)
