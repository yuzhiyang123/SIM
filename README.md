# SIM (Stacked Intelligent Metasurfaces) Beamforming

PyTorch implementation of over-the-air gradient computation for multi-layer reconfigurable metasurfaces in wireless communications.

## Key Features

- **Physical gradient computation** via TDD channel reciprocity (no explicit CSI required)
- **Multiple optimization algorithms**: UE-ZF, BS-ZF, baseline precoding (MRT/ZF/MMSE)
- **Time-varying channel tracking** experiments
- **Comprehensive comparisons** between projection gradient and full reoptimization

## Quick Start

```bash
# Setup environment
conda create -n sim python=3.11
conda activate sim
pip install -r requirements.txt

# Run experiments
python run_comparison.py          # Static/time-varying convergence (2-3 min)
python run_tracking_simple.py     # Channel tracking experiment (3-5 min)
```

## Experimental Results

### 1. Static Channel Convergence (`convergence_comparison.png`)

![Convergence Comparison](convergence_comparison.png)

**Key findings**:
- ✅ **UE-ZF**: 0.30 → **1.60 bps/Hz** (excellent, 5x improvement)
- ❌ **UE-ZF (projection)**: 0.30 → 0.26 bps/Hz (fails, 83% loss)
- ❌ **BS-ZF**: 0.30 → 0.16 bps/Hz (broken, needs debugging)
- 🔹 **Baselines (MRT/ZF/MMSE)**: Fixed at 0.42 bps/Hz (SIM not optimized)

### 2. Channel Tracking Performance (`channel_tracking_simple.png`)

![Channel Tracking](channel_tracking_simple.png)

**Setup**:
- Phase 1: Optimize to ~1.60 bps/Hz (100 iter, static)
- Phase 2: Track 300 channel changes (ρ=0.95, ~3 km/h pedestrian speed)

**Results**:

| Strategy | Avg Rate | Total TX | Status |
|----------|----------|---------|---------|
| **Full-20** | **0.40** | 6000 | ✅ Best (but 10x cost) |
| Freeze | 0.32 | 0 | 🔹 Baseline (no update) |
| Hybrid(10:1) | 0.31 | 1140 | ⚠️ Barely helps |
| **Projection-2** | **0.25** | 600 | ❌ **FAILS** |
| Projection-5 | 0.23 | 1500 | ❌ **Worse!** |

**Critical findings**:
1. 🚨 **Projection gradient completely fails**: 0.25 < 0.32 (worse than no update!)
2. 📉 **Severe performance degradation**: From 1.60 → 0.30-0.40 (75-80% loss)
3. 💰 **Full reopt works but is expensive**: 10x transmission cost
4. 🔄 **More projection steps → worse**: Projection-5 < Projection-2
5. 🤷 **Hybrid barely helps**: Almost same as Freeze baseline

### 3. Numerical Results (`tracking_results.json`)

Detailed metrics including average rates, minimum rates, standard deviation, and transmission counts for all strategies.

## Implications

### ✅ Suitable Scenarios
- **Quasi-static channels** (IoT devices, indoor environments)
- **Low-mobility scenarios** (pedestrian speeds, v < 5 km/h)
- **High SNR regime** where optimization brings significant gains

### ❌ Unsuitable Scenarios
- **Mobile channels** (vehicular, high-speed trains)
- **Frequent channel changes** (projection fails to track)
- **Real-time adaptation** (full reopt too expensive)

### 📝 Paper Recommendations
1. **Honestly report limitation**: "Projection gradient fails in mobile scenarios"
2. **Clarify application scope**: "Suitable for quasi-static environments only"
3. **Future work**: Predictive tracking, faster hardware, adaptive hybrid strategies

## Project Structure

```
SIM/
├── SIM_basis.py              # Core simulation engine
├── iter_old.py               # UE-ZF and BS-ZF algorithms
├── iter.py                   # Utility functions (decompose, calc_rate)
├── optimizer.py              # Custom constrained optimizers
├── setup.py                  # Configuration (M, L, N, rho, etc.)
├── baseline.py               # Traditional precoding (MRT/ZF/MMSE)
├── run_comparison.py         # Static/time-varying experiments
├── tracking_utils.py         # Channel tracking framework
├── plot_tracking.py          # Visualization tools
├── run_tracking_simple.py    # Main tracking experiment
└── requirements.txt          # Dependencies
```

## Key Parameters

- `M = 4`: Number of users
- `layers = 4`: Number of SIM layers (L)
- `atoms_num = 49`: Meta-atoms per layer (N = 7×7)
- `rho = 0.95`: Channel correlation (0.95 ≈ 3 km/h pedestrian speed)
- `Pt = 20 dBm`: Total transmit power
- `sigma = -44 dBm`: Noise power

## Citation

If you use this code, please cite the original paper (when published).

## Contact

For questions or collaborations, please open an issue on GitHub.

---

**Note**: This implementation includes bug fixes and new tracking experiments. See commit history for details.
