"""
Plot tracking results using SUM RATE (compatible with old_code style)

This plots sum of all users' rates instead of average per-user rate.
Y-axis: "Sum Rate (bps/Hz)" = sum of M users' rates

Note: Only shows sum rate (no per-user subplots) to maintain consistency.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_sumrate_comparison(results_dict, save_path='channel_tracking_sumrate.png'):
    """
    Plot tracking results using SUM RATE metric (single large plot).
    
    Args:
        results_dict: Dictionary of results from tracking experiments
                     Each entry should have 'per_user_rates' (T, M) array
        save_path: Output filename
    """
    # Create single large figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    
    # Plot sum rate over time
    for name, results in results_dict.items():
        per_user_rates = results['per_user_rates']
        
        # Calculate sum rate (sum across users)
        sum_rates = per_user_rates.sum(axis=1)
        
        color = colors.get(name, 'black')
        linestyle = linestyles.get(name, '-')
        
        # Plot sum rate
        ax.plot(
            sum_rates,
            label=f"{name} (TX={results['total_transmissions']}, avg={sum_rates.mean():.2f})",
            color=color,
            linestyle=linestyle,
            alpha=0.7,
            linewidth=2.0
        )
        
        # Accumulate cost info
        tx_count = results['total_transmissions']
        tx_pct = int(tx_count / 60) if tx_count > 0 else 0
        cost_text += f"• {name}: {tx_count} ({tx_pct}%)\n"
    
    # Configure plot
    ax.set_xlabel('Channel Changes (Time)', fontsize=12)
    ax.set_ylabel(f'Sum Rate (bps/Hz, M={M} users)', fontsize=12, fontweight='bold')
    ax.set_title('Channel Tracking: Sum Rate Performance vs Cost Trade-off', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Add cost annotation box
    ax.text(
        0.98, 0.02, cost_text.strip(),
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment='bottom',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    )
    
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
