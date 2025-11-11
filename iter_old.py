import torch
from SIM_basis import StackedSurface


def decompose(output, ref_signal):
    tmp = output @ ref_signal.H
    signal_component = torch.diagonal(tmp)
    inference_component = tmp - signal_component
    return signal_component, inference_component

def calc_rate(clean_outputs, ref_signal, noise_level):
    signal_component, inference_component = decompose(clean_outputs, ref_signal)

    signal_power = signal_component.real * signal_component.real + signal_component.imag * signal_component.imag
    inference_power = inference_component.real * inference_component.real + inference_component.imag * inference_component.imag

    total_inf = torch.sum(inference_power, dim=1)
    rate = 1 + signal_power / (total_inf + noise_level)
    return torch.log(rate) / torch.log(torch.tensor(2.0)), signal_power, total_inf

def iter_UE_ZF(sim: StackedSurface, penalty_weight: float, UE_max_power: float,
               UE_alpha: float, calc_grad_proj: bool=False, filter_signal_first: bool=False,
               penalty_forward_correction: bool=False):
    # SIM transmit ref signal
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)
    signal, inf = decompose(noisy_outputs, sim.ref_signal)

    if filter_signal_first:
        # Filter signal first: extract desired signal via matched filtering before computing gradient
        # y_filt = noisy_outputs @ ref_signal^H, then reconstruct y_main from desired signal only
        y_filt = noisy_outputs @ sim.ref_signal.conj().T  # (M, M)
        signal_diag = torch.diag(y_filt)  # (M,) - desired signal components
        y_main = torch.diag(signal_diag) @ sim.ref_signal  # (M, M) - reconstructed from desired signal only

        # Compute grad_main from filtered signal
        sig2_main = y_main.real * y_main.real + y_main.imag * y_main.imag
        grad_main = y_main / torch.sum(sig2_main, dim=1, keepdim=True)
    else:
        # Original: use full noisy output
        sig2 = noisy_outputs.real * noisy_outputs.real + noisy_outputs.imag * noisy_outputs.imag
        grad_main = noisy_outputs / torch.sum(sig2, dim=1, keepdim=True)

    grad_pen = inf @ sim.ref_signal

    if penalty_forward_correction:
        # Penalty as forward correction (similar to BS_ZF): only send grad_main in backward
        raw_grad = grad_main * UE_alpha
    else:
        # Original: mix penalty into backward signal
        raw_grad = (grad_main - penalty_weight * grad_pen) * UE_alpha

    # print(grad_main, grad_pen)
    # print(raw_grad, UE_max_power)

    # normalize (if needed)
    raw_grad_pow = raw_grad.real * raw_grad.real + raw_grad.imag * raw_grad.imag
    avg_pow = raw_grad_pow.mean(dim=1, keepdim=True)
    amp = torch.where(UE_max_power > avg_pow, 1, torch.sqrt(UE_max_power / avg_pow))

    # backprop
    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        # Corrected projection: project actual backward signals onto column space of W
        # This is the correct interpretation of paper Equation 325
        all_back_signals = list(all_back_signals)
        projected_signals = []
        for i, (W, B_actual) in enumerate(zip(all_weights, all_back_signals)):
            # W: (N, M), B_actual: (N, M)
            # Projection matrix P = W @ (W^H W)^{-1} @ W^H
            WH = W.conj().T  # (M, N)
            WH_W = WH @ W    # (M, M)
            # Add regularization to avoid singularity
            reg = 1e-6 * torch.eye(WH_W.shape[0], dtype=WH_W.dtype, device=WH_W.device)
            WH_W_inv = torch.inverse(WH_W + reg)
            # Projection matrix
            P = W @ WH_W_inv @ WH  # (N, N)
            # Project actual backward signal onto column space of W
            B_proj = P @ B_actual  # (N, N) @ (N, M) = (N, M)
            projected_signals.append(B_proj)
        all_back_signals = projected_signals

    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)

    all_back_signals = [s.conj()/UE_alpha for s in all_back_signals]

    # Compute phi gradients
    if penalty_forward_correction:
        # Apply penalty as forward correction (similar to BS_ZF)
        # Use the CORRECT penalty term computed from forward output (not backward signal!)
        grad_pen_fwd = grad_pen * penalty_weight  # Use the pre-computed grad_pen from line 44
        _, _, all_phi_pen, _ = sim.forward_transmission(grad_pen_fwd)

        all_phi_grads = []
        for bs, fs, ps in zip(all_back_signals, all_forward_signals, all_phi_pen):
            fs_corrected = fs - ps  # Subtract penalty term
            all_phi_grads.append(torch.sum(bs * fs_corrected.conj(), dim=1))
    else:
        # Original: penalty already mixed in backward signal
        all_phi_grads = []
        for bs, fs in zip(all_back_signals, all_forward_signals):
            all_phi_grads.append(torch.sum(bs * fs.conj(), dim=1))
    # print(all_phi_grads)

    return P_grad, all_phi_grads, rate, signal_power, inf_power, 0.


def iter_BS_ZF(sim: StackedSurface, penalty_weight: float, UE_max_power: float,
               UE_alpha: float, calc_grad_proj: bool = False):
    # SIM transmit ref signal
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)
    noisy_signal, _ = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_signal.real * noisy_signal.real + noisy_outputs.imag * noisy_outputs.imag
    transmit_pow = 1 / sig2
    amp = torch.where(UE_max_power > transmit_pow, 1, torch.sqrt(UE_max_power / transmit_pow))
    raw_grad = sim.ref_signal / noisy_signal

    # backprop
    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        # Corrected projection: project actual backward signals onto column space of W
        # This is the correct interpretation of paper Equation 325
        all_back_signals = list(all_back_signals)
        projected_signals = []
        for i, (W, B_actual) in enumerate(zip(all_weights, all_back_signals)):
            # W: (N, M), B_actual: (N, M)
            # Projection matrix P = W @ (W^H W)^{-1} @ W^H
            WH = W.conj().T  # (M, N)
            WH_W = WH @ W    # (M, M)
            # Add regularization to avoid singularity
            reg = 1e-6 * torch.eye(WH_W.shape[0], dtype=WH_W.dtype, device=WH_W.device)
            WH_W_inv = torch.inverse(WH_W + reg)
            # Projection matrix
            P = W @ WH_W_inv @ WH  # (N, N)
            # Project actual backward signal onto column space of W
            B_proj = P @ B_actual  # (N, N) @ (N, M) = (N, M)
            projected_signals.append(B_proj)
        all_back_signals = projected_signals

    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)
    all_back_signals = [s.conj() / UE_alpha for s in all_back_signals]
    back_received_signal = back_received_signal.conj()

    # calculate forward signal (gradient)
    _, inf = decompose(back_received_signal, sim.ref_signal)
    grad_pen = inf @ sim.ref_signal * penalty_weight
    _, _, all_phi_pen, _ = sim.forward_transmission(grad_pen)

    all_phi_grads = []
    for bs, fs, ps in zip(all_back_signals, all_forward_signals, all_phi_pen):
        fs = fs - ps
        all_phi_grads.append(torch.sum(bs * fs.conj(), dim=1))

    return P_grad, all_phi_grads, rate, signal_power, inf_power, 0.
