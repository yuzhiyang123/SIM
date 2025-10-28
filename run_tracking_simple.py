"""
Channel Tracking Experiment - Simple Version

Tests different tracking strategies in time-varying channel:
- Freeze: No updates (lower bound)
- Projection: Fast, low-cost updates with projection gradient
- Full: Slow, high-cost updates with full gradient (upper bound)
- Hybrid: Combines frequent projection with periodic full reopt

Key insight: Trade-off between performance and transmission cost
"""
from setup import StackSurfaceConfig
from tracking_utils import run_channel_tracking, run_hybrid_tracking
from plot_tracking import plot_simple_comparison, print_summary_table, print_insights


def main():
    print("="*80)
    print("CHANNEL TRACKING EXPERIMENT")
    print("="*80)

    # Configuration
    params = StackSurfaceConfig()
    params.rho = 0.95  # Channel correlation (0.95 = low mobility ~3 km/h)
    params.optimizer = {'name': 'momentum', 'lr': 0.8, 'momentum': 0.9}

    T_channel = 300  # Number of channel changes to track
    seed = 42

    print(f"\nConfiguration:")
    print(f"  M = {params.M} users")
    print(f"  L = {params.layers} SIM layers")
    print(f"  N = {params.atoms_num} meta-atoms per layer")
    print(f"  Channel correlation: ρ = {params.rho}")
    print(f"  Tracking duration: {T_channel} channel changes")
    print(f"  Seed: {seed}")

    print("\n" + "="*80)
    print("PHASE 1: Initial Optimization (100 iters, static channel)")
    print("All strategies start from same optimized configuration")
    print("="*80)

    print("\n" + "="*80)
    print("PHASE 2: Channel Tracking (300 channel changes)")
    print("Channel changes every iteration (rho=0.95 correlation)")
    print("="*80)

    # Define tracking strategies
    strategies = {
        'Freeze': {
            'name': 'Freeze',
            'update_iters': 0,
            'use_projection': False,
            'learning_rate': 0.8,
        },

        'Projection-2 (lr=1.0)': {
            'name': 'Projection-2 (lr=1.0)',
            'update_iters': 2,
            'use_projection': True,
            'learning_rate': 1.0,  # Aggressive: 2 steps must be large
        },

        'Projection-5 (lr=0.8)': {
            'name': 'Projection-5 (lr=0.8)',
            'update_iters': 5,
            'use_projection': True,
            'learning_rate': 0.8,  # More steps, can be conservative
        },

        'Full-20': {
            'name': 'Full-20',
            'update_iters': 20,
            'use_projection': False,
            'learning_rate': 0.8,  # Conservative: 20 steps for stable convergence
        },
    }

    # Run basic tracking strategies
    results = {}
    for name, config in strategies.items():
        print(f"\n{'='*80}")
        results[name] = run_channel_tracking(params, config, T_channel, seed)
        print(f"{'='*80}")

    # Run hybrid strategy separately
    print(f"\n{'='*80}")
    results['Hybrid(10:1)'] = run_hybrid_tracking(
        params,
        proj_iters=2,
        full_iters=20,
        full_every=10,  # Every 10 channel changes, do full reopt
        proj_lr=1.0,    # Aggressive for projection
        full_lr=0.8,    # Conservative for full
        T_channel=T_channel,
        seed=seed
    )
    print(f"{'='*80}")

    # Visualization
    print(f"\n{'='*80}")
    print("GENERATING PLOTS")
    print("="*80)
    plot_simple_comparison(results, 'channel_tracking_simple.png')

    # Print summary
    print_summary_table(results)
    print_insights(results)

    # Save results to file (optional)
    import json
    results_serializable = {}
    for name, res in results.items():
        results_serializable[name] = {
            'avg_rate': float(res['avg_rate']),
            'min_rate': float(res['min_rate']),
            'std_rate': float(res['std_rate']),
            'total_transmissions': int(res['total_transmissions']),
            'initial_rate': float(res['initial_rate']),
        }

    with open('tracking_results.json', 'w') as f:
        json.dump(results_serializable, f, indent=2)
    print("\n[Saved] tracking_results.json")

    print("\n" + "="*80)
    print("EXPERIMENT COMPLETED")
    print("="*80)
    print("Output files:")
    print("  • channel_tracking_simple.png - Visualization")
    print("  • tracking_results.json - Numerical results")
    print("\nNext steps:")
    print("  • Test different ρ values (0.90, 0.95, 0.98) for speed sensitivity")
    print("  • Test different hybrid ratios (5:1, 10:1, 20:1)")
    print("  • Compare with periodic CSI re-estimation baseline")
    print("="*80)


if __name__ == '__main__':
    main()
