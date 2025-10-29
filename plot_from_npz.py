"""
Plot tracking results from .npz file (incremental plotting support)

Usage:
    # Plot all curves from existing .npz
    python plot_from_npz.py

    # Add new strategy and replot
    python plot_from_npz.py --add-strategy "NewStrategy" --update-iters 10

This script allows you to add new tracking curves without re-running all experiments.
"""

import numpy as np
import matplotlib.pyplot as plt
from plot_tracking import plot_simple_comparison
import argparse

def load_tracking_results(npz_path='tracking_results.npz'):
    """
    Load tracking results from .npz file
    
    Returns:
        params (dict): Global parameters (M, L, N, rho, etc.)
        results (dict): Per-strategy results with raw data
    """
    data = np.load(npz_path, allow_pickle=True)
    
    # Extract global parameters
    params = {
        'M': int(data['M']),
        'L': int(data['L']),
        'N': int(data['N']),
        'rho': float(data['rho']),
        'Pt': float(data['Pt']),
        'sigma': float(data['sigma']),
        'T_channel': int(data['T_channel']),
        'seed': int(data['seed']),
    }
    
    # Extract strategy name mappings
    strategy_names_str = str(data['_strategy_names'])
    strategy_safe_names_str = str(data['_strategy_safe_names'])

    strategy_names_list = strategy_names_str.split('|||')
    strategy_safe_names_list = strategy_safe_names_str.split('|||')

    # Create mapping from safe_name to display_name
    name_mapping = dict(zip(strategy_safe_names_list, strategy_names_list))

    # Extract per-strategy results
    results = {}

    # Reconstruct results for each strategy
    for safe_name, display_name in name_mapping.items():
        
        # Load data
        rates = data[f'{safe_name}__rates']
        per_user_rates = data[f'{safe_name}__per_user_rates']
        config = data[f'{safe_name}__config']
        stats = data[f'{safe_name}__stats']
        
        results[display_name] = {
            'rates_over_time': rates,  # Keep as numpy array
            'per_user_rates': per_user_rates,  # Keep as numpy array
            'update_iters': int(config[0]),
            'use_projection': bool(config[1]),
            'learning_rate': float(config[2]),
            'total_transmissions': int(config[3]),
            'avg_rate': float(stats[0]),
            'min_rate': float(stats[1]),
            'std_rate': float(stats[2]),
            'initial_rate': float(stats[3]),
        }
    
    return params, results

def print_npz_info(npz_path='tracking_results.npz'):
    """Print information about saved .npz file"""
    params, results = load_tracking_results(npz_path)
    
    print("="*80)
    print("NPZ FILE INFORMATION")
    print("="*80)
    
    print("\nGlobal Parameters:")
    for key, val in params.items():
        print(f"  {key}: {val}")
    
    print(f"\nNumber of strategies: {len(results)}")
    print("\nStrategies:")
    for name, res in results.items():
        print(f"  • {name}")
        print(f"      Config: {res['update_iters']} iters, proj={res['use_projection']}, lr={res['learning_rate']}")
        print(f"      Results: avg={res['avg_rate']:.3f}, TX={res['total_transmissions']}")
        print(f"      Data shape: {len(res['rates'])} time steps, {len(res['per_user_rates'][0])} users")
    
    print("="*80)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot tracking results from .npz file')
    parser.add_argument('--npz', default='tracking_results.npz', help='Path to .npz file')
    parser.add_argument('--output', default='channel_tracking_from_npz.png', help='Output plot file')
    parser.add_argument('--info', action='store_true', help='Print .npz file info and exit')
    args = parser.parse_args()
    
    if args.info:
        print_npz_info(args.npz)
    else:
        # Load data
        params, results = load_tracking_results(args.npz)
        
        print(f"Loaded {len(results)} strategies from {args.npz}")
        print(f"Parameters: M={params['M']}, L={params['L']}, ρ={params['rho']}, T={params['T_channel']}")
        
        # Plot
        plot_simple_comparison(results, args.output)
        print(f"\n✅ Saved plot to {args.output}")
