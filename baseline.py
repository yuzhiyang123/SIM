"""
Baseline precoding algorithms for comparison with SIM-based methods.

These algorithms require full Channel State Information (CSI) and do not use
over-the-air gradient computation. They serve as baselines to demonstrate
the advantage of SIM-based beamforming.

Implemented baselines:
- MRT (Maximum Ratio Transmission): Precoder = H^H
- ZF (Zero-Forcing): Precoder = H^H(HH^H)^(-1)
- MMSE (Minimum Mean Square Error): Precoder = H^H(HH^H + σ²I)^(-1)
"""
import torch
import numpy as np
from SIM_basis import StackedSurface


def get_effective_channel(sim: StackedSurface):
    """
    Get the effective channel matrix H from BS to UE through SIM.

    In practice, this requires channel estimation. For simulation,
    we compute it directly from the system model.

    Returns:
        H: Effective channel matrix (M x M complex)
    """
    # Forward path: BS -> SIM layers -> UE
    # H = G @ prod(diag(phi_i) @ W_i) @ W_0 @ diag(sqrt(P))

    P_sqrt = torch.diag(torch.sqrt(sim.P)).to(dtype=torch.complex64)

    weight = sim.w0
    for i in range(sim.layers):
        weight = torch.diag_embed(sim.phis[i]) @ weight
        if i < sim.layers - 1:
            weight = sim.w @ weight

    H = sim.G @ weight @ P_sqrt
    return H


def precoder_MRT(H, Pt):
    """
    Maximum Ratio Transmission precoding.

    Precoder: F = sqrt(Pt) * H^H / ||H^H||_F

    Optimal for single-user scenario, simple but causes interference.
    """
    F = H.conj().T  # H^H (Hermitian transpose)

    # Normalize to satisfy power constraint
    power = torch.sum(F.abs() ** 2)
    F = F * torch.sqrt(Pt / power)

    return F


def precoder_ZF(H, Pt, reg=1e-8):
    """
    Zero-Forcing precoding.

    Precoder: F = sqrt(Pt) * H^H(HH^H)^(-1) / ||H^H(HH^H)^(-1)||_F

    Eliminates inter-user interference but suffers at low SNR.
    """
    # ZF: F = H^H(HH^H)^(-1)
    HHH = H @ H.conj().T

    # Add regularization for numerical stability
    HHH = HHH + reg * torch.eye(HHH.shape[0], dtype=HHH.dtype)

    F = H.conj().T @ torch.linalg.inv(HHH)

    # Normalize to satisfy power constraint
    power = torch.sum(F.abs() ** 2)
    F = F * torch.sqrt(Pt / power)

    return F


def precoder_MMSE(H, Pt, sigma2, reg=1e-8):
    """
    Minimum Mean Square Error precoding.

    Precoder: F = sqrt(Pt) * H^H(HH^H + σ²I)^(-1) / ||H^H(HH^H + σ²I)^(-1)||_F

    Balances interference cancellation and noise amplification.
    """
    # MMSE: F = H^H(HH^H + σ²I)^(-1)
    HHH = H @ H.conj().T

    # Add noise term and regularization
    HHH = HHH + (sigma2 + reg) * torch.eye(HHH.shape[0], dtype=HHH.dtype)

    F = H.conj().T @ torch.linalg.inv(HHH)

    # Normalize to satisfy power constraint
    power = torch.sum(F.abs() ** 2)
    F = F * torch.sqrt(Pt / power)

    return F


def eval_baseline(sim: StackedSurface, precoder_type='MRT'):
    """
    Evaluate baseline precoding algorithm performance.

    Args:
        sim: StackedSurface instance (with fixed phase configuration)
        precoder_type: 'MRT', 'ZF', or 'MMSE'

    Returns:
        rate: Achievable rate per user (M,)
        signal_power: Signal power per user (M,)
        inf_power: Interference power per user (M,)
    """
    # Get effective channel
    H = get_effective_channel(sim)

    # Compute precoder
    if precoder_type == 'MRT':
        F = precoder_MRT(H, sim.Pt)
    elif precoder_type == 'ZF':
        F = precoder_ZF(H, sim.Pt)
    elif precoder_type == 'MMSE':
        F = precoder_MMSE(H, sim.Pt, sim.sigma)
    else:
        raise ValueError(f"Unknown precoder type: {precoder_type}")

    # Transmit signal: y = H @ F @ s + n
    # For rate calculation, use ref_signal as transmitted symbols
    received = H @ F @ sim.ref_signal

    # Compute rate (without noise for fair comparison with clean_outputs)
    signal_component = torch.diagonal(received @ sim.ref_signal.H)
    signal_power = signal_component.abs() ** 2

    # Interference
    interference = received @ sim.ref_signal.H - torch.diag(signal_component)
    inf_power_total = (interference.abs() ** 2).sum(dim=1)

    # Rate: log2(1 + signal / (interference + noise))
    SINR = signal_power / (inf_power_total + sim.sigma)
    rate = torch.log2(1 + SINR)

    return rate, signal_power, inf_power_total


def iter_baseline(sim: StackedSurface, precoder_type='MRT', **kwargs):
    """
    Wrapper to match the interface of iter_UE_ZF and iter_BS_ZF.

    Baseline methods do not optimize, so this just evaluates performance.
    Phase shifts remain fixed at their initial random values.

    Returns same format as iter_UE_ZF:
        P_grad, all_phi_grads, rate, signal_power, inf_power, extra
    """
    rate, signal_power, inf_power = eval_baseline(sim, precoder_type)

    # Return zero gradients (no optimization performed)
    P_grad = torch.zeros_like(sim.P)
    all_phi_grads = [torch.zeros_like(phi) for phi in sim.phis]

    return P_grad, all_phi_grads, rate, signal_power, inf_power, 0.
