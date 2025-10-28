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
