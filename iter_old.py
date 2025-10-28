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
               UE_alpha: float, calc_grad_proj: bool=False):
    # SIM transmit ref signal
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)
    signal, inf = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_outputs.real * noisy_outputs.real + noisy_outputs.imag * noisy_outputs.imag
    grad_main = noisy_outputs / torch.sum(sig2, dim=1, keepdim=True)
    grad_pen = inf @ sim.ref_signal
    # print(grad_main, grad_pen)
    raw_grad = (grad_main - penalty_weight * grad_pen) * UE_alpha
    # print(raw_grad, UE_max_power)

    # normalize (if needed)
    raw_grad_pow = raw_grad.real * raw_grad.real + raw_grad.imag * raw_grad.imag
    avg_pow = raw_grad_pow.mean(dim=1, keepdim=True)
    amp = torch.where(UE_max_power > avg_pow, 1, torch.sqrt(UE_max_power / avg_pow))

    # backprop
    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        all_back_signals = sim.calc_pinv(back_received_signal, all_weights)

    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)

    all_back_signals = [s.conj()/UE_alpha for s in all_back_signals]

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
        all_back_signals = sim.calc_pinv(back_received_signal, all_weights)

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
