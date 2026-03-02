import torch
from SIM_basis import StackedSurface


EPS_LOG = 1e-12


def decompose(output, ref_signal):
    tmp = output @ ref_signal.H
    signal_component = torch.diagonal(tmp)
    inference_component = tmp - signal_component
    return signal_component, inference_component


def calc_rate(clean_outputs, ref_signal, noise_level):
    signal_component, inference_component = decompose(clean_outputs, ref_signal)
    signal_power = signal_component.real ** 2 + signal_component.imag ** 2
    inference_power = inference_component.real ** 2 + inference_component.imag ** 2
    total_inf = torch.sum(inference_power, dim=1, keepdim=False)
    noise = torch.as_tensor(noise_level, dtype=signal_power.dtype, device=signal_power.device)
    denom = total_inf + noise
    rate = torch.log2(1 + signal_power / denom)
    return rate, signal_power, total_inf


def iter_UE_ZF(sim: StackedSurface,
               penalty_weight: float,
               UE_max_power: float,
               UE_alpha: float,
               calc_grad_proj: bool = False,
               *,
               only_eval: bool = False,
               debug: bool = False,
               return_stats: bool = False):
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)

    if debug:
        print(signal_power, inf_power)

    if only_eval:
        if return_stats:
            stats = {
                "method": "UE-ZF-proj" if calc_grad_proj else "UE-ZF",
                "main_grad_energy": float("nan"),
                "penalty_grad_unscaled_energy": float("nan"),
                "penalty_grad_scaled_energy": float("nan"),
                "backward_grad_energy": float("nan"),
            }
            return None, None, rate, signal_power, inf_power, 0., stats
        return None, None, rate, signal_power, inf_power, 0.

    signal, inf = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_outputs.real ** 2 + noisy_outputs.imag ** 2
    grad_main = noisy_outputs / torch.sum(sig2, dim=1, keepdim=True)
    inf2 = inf.real ** 2 + inf.imag ** 2
    inf_pow_per_user = torch.sum(inf2, dim=1, keepdim=True)
    inf_norm = inf / (inf_pow_per_user + EPS_LOG)
    grad_pen = inf_norm @ sim.ref_signal
    grad1 = grad_main
    grad2 = grad_pen * penalty_weight
    raw_grad = (grad1 - grad2) * UE_alpha
    loss1 = torch.log(torch.sum(sig2, dim=1, keepdim=True)).sum()
    loss2 = torch.log(inf_pow_per_user + EPS_LOG).sum()

    if debug:
        raw_grad1_energy = (grad1.real ** 2 + grad1.imag ** 2).mean().item()
        raw_grad2_energy = (grad2.real ** 2 + grad2.imag ** 2).mean().item()
        print(f"[iter_UE_ZF][debug] raw_grad_energy(main)={raw_grad1_energy:.6e}, pen={raw_grad2_energy:.6e}")
        print("loss1:", loss1, "loss2: ", loss2)

    raw_grad_pow = raw_grad.real ** 2 + raw_grad.imag ** 2
    avg_pow = raw_grad_pow.mean(dim=1, keepdim=True)
    ue_max = torch.as_tensor(UE_max_power, dtype=avg_pow.dtype, device=avg_pow.device)
    amp = torch.where(ue_max > avg_pow, torch.ones_like(avg_pow), torch.sqrt(ue_max / avg_pow))

    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        all_back_signals = sim.calc_pinv(back_received_signal, all_weights)

    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)

    all_back_signals = [s.conj() / UE_alpha for s in all_back_signals]
    all_phi_grads = [torch.sum(bs * fs.conj(), dim=1) for bs, fs in zip(all_back_signals, all_forward_signals)]

    if debug:
        P_grad_energy = (P_grad ** 2).mean().item()
        phi_grad_energies = [(g.real ** 2 + g.imag ** 2).mean().item() for g in all_phi_grads]
        phi_grad_energy_avg = sum(phi_grad_energies) / len(phi_grad_energies)
        print(f"[iter_UE_ZF][debug] P_grad_energy={P_grad_energy:.6e}")
        print(f"[iter_UE_ZF][debug] phi_grad_energy(avg over layers)={phi_grad_energy_avg:.6e}")

    if return_stats:
        stats = {
            "method": "UE-ZF-proj" if calc_grad_proj else "UE-ZF",
            "main_grad_energy": (grad1.real ** 2 + grad1.imag ** 2).mean().item(),
            "penalty_grad_unscaled_energy": (grad_pen.real ** 2 + grad_pen.imag ** 2).mean().item(),
            "penalty_grad_scaled_energy": (grad2.real ** 2 + grad2.imag ** 2).mean().item(),
            "backward_grad_energy": (back_received_signal.real ** 2 + back_received_signal.imag ** 2).mean().item(),
        }
        return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2, stats

    return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2


def iter_BS_ZF(sim: StackedSurface,
               penalty_weight: float,
               UE_max_power: float,
               UE_alpha: float,
               calc_grad_proj: bool = False,
               *,
               only_eval: bool = False,
               debug: bool = False,
               return_stats: bool = False):
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)

    if only_eval:
        if return_stats:
            stats = {
                "method": "BS-ZF-proj" if calc_grad_proj else "BS-ZF",
                "main_grad_energy": float("nan"),
                "penalty_grad_unscaled_energy": float("nan"),
                "penalty_grad_scaled_energy": float("nan"),
                "backward_grad_energy": float("nan"),
            }
            return None, None, rate, signal_power, inf_power, 0., stats
        return None, None, rate, signal_power, inf_power, 0.

    noisy_signal, _ = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_signal.real * noisy_signal.real + noisy_signal.imag * noisy_signal.imag
    transmit_pow = 1 / sig2
    amp = torch.where(UE_max_power > transmit_pow, 1, torch.sqrt(UE_max_power / transmit_pow))
    raw_grad = sim.ref_signal / noisy_signal
    loss1 = torch.log(torch.sum(sig2, dim=1, keepdim=True)).sum()

    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        all_back_signals = sim.calc_pinv(back_received_signal, all_weights)

    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)
    all_back_signals = [s.conj() / UE_alpha for s in all_back_signals]
    back_received_signal = back_received_signal.conj()

    _, inf = decompose(back_received_signal, sim.ref_signal)
    inf2 = inf.real ** 2 + inf.imag ** 2
    inf_pow_per_user = torch.sum(inf2, dim=1, keepdim=True)
    loss2 = torch.log(inf_pow_per_user + EPS_LOG).sum()
    grad_pen_unscaled = (inf / (inf_pow_per_user + EPS_LOG)) @ sim.ref_signal
    grad_pen = grad_pen_unscaled * penalty_weight
    _, _, all_phi_pen, _ = sim.forward_transmission(grad_pen)

    all_phi_grads = []
    all_phi_main = []
    all_phi_pen_comp = []
    for bs, fs, ps in zip(all_back_signals, all_forward_signals, all_phi_pen):
        phi_main = torch.sum(bs * fs.conj(), dim=1)
        phi_pen = torch.sum(bs * ps.conj(), dim=1)
        all_phi_main.append(phi_main)
        all_phi_pen_comp.append(phi_pen)
        all_phi_grads.append(phi_main - phi_pen)

    if debug:
        P_grad_energy = (P_grad ** 2).mean().item()
        phi_grad_energies = [(g.real ** 2 + g.imag ** 2).mean().item() for g in all_phi_grads]
        print(f"[iter_BS_ZF][debug] P_grad_energy={P_grad_energy:.6e}")
        print(f"[iter_BS_ZF][debug] phi_grad_energy(avg over layers)={sum(phi_grad_energies)/len(phi_grad_energies):.6e}")

    if return_stats:
        penalty_scaled_energy = torch.stack([(g.real ** 2 + g.imag ** 2).mean() for g in all_phi_pen_comp]).mean().item()
        stats = {
            "method": "BS-ZF-proj" if calc_grad_proj else "BS-ZF",
            "main_grad_energy": torch.stack([(g.real ** 2 + g.imag ** 2).mean() for g in all_phi_main]).mean().item(),
            "penalty_grad_unscaled_energy": penalty_scaled_energy / (penalty_weight ** 2 + 1e-12),
            "penalty_grad_scaled_energy": penalty_scaled_energy,
            "backward_grad_energy": (back_received_signal.real ** 2 + back_received_signal.imag ** 2).mean().item(),
        }
        return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2, stats

    return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2
