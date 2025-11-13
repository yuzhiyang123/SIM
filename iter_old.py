import torch
from SIM_basis import StackedSurface


def decompose(output, ref_signal):
    tmp = output @ ref_signal.H
    signal_component = torch.diagonal(tmp)
    inference_component = tmp - signal_component
    return signal_component, inference_component


def calc_rate(clean_outputs, ref_signal, noise_level):
    # 仍使用你的分解逻辑
    signal_component, inference_component = decompose(clean_outputs, ref_signal)
    # 功率
    signal_power = signal_component.real ** 2 + signal_component.imag ** 2  # (M, T)
    inference_power = inference_component.real ** 2 + inference_component.imag ** 2  # (M, T)

    # 干扰功率（沿时间维求和）
    total_inf = torch.sum(inference_power, dim=1, keepdim=False)  # (M,)

    # 数值/设备对齐：noise_level -> 张量
    noise = torch.as_tensor(noise_level, dtype=signal_power.dtype, device=signal_power.device)

    denom = total_inf+ noise
    rate = torch.log2(1 + signal_power / denom)

    return rate, signal_power, total_inf


def iter_UE_ZF(sim: StackedSurface,
               penalty_weight: float,
               UE_max_power: float,
               UE_alpha: float,
               calc_grad_proj: bool = False,
               *,
               only_eval: bool = False,
               debug: bool = False):
    """
    only_eval=True: 仅计算 rate/signal/inf，不做反传与梯度计算（返回 P_grad/phi_grads 为 None）
    debug=True: 打印 signal power、interference power、梯度能量和 raw grad 的摘要
    """
    # 前向
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)

    # ---- debug 输出（摘要：按用户聚合）----
    if debug:
        # 按时间聚合，得到每个用户的总功率
        sig_sum = signal_power  # (M,)
        inf_sum = inf_power  # (M,)

        def _summ(v):  # min / mean / max 简明摘要
            return float(v.min().item()), float(v.mean().item()), float(v.max().item())

        smin, smean, smax = _summ(sig_sum)
        imin, imean, imax = _summ(inf_sum)
        print(f"[iter_UE_ZF][debug] signal_power(sum_T) min/mean/max = {smin:.3e}/{smean:.3e}/{smax:.3e}")
        print(f"[iter_UE_ZF][debug]   inf_power(sum_T) min/mean/max = {imin:.3e}/{imean:.3e}/{imax:.3e}")

    # 仅评估：不做任何梯度/反传
    if only_eval:
        return None, None, rate, signal_power, inf_power, 0.

    # ===== 以下为需要更新时才走的路径 =====
    # 按你的原逻辑构造 UE 侧"目标"梯度
    signal, inf = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_outputs.real ** 2 + noisy_outputs.imag ** 2
    grad_main = noisy_outputs / torch.sum(sig2, dim=1, keepdim=True)
    grad_pen = inf @ sim.ref_signal
    grad1 = grad_main
    grad2 = grad_pen * penalty_weight
    raw_grad = (grad1-grad2) * UE_alpha
    loss1 = torch.log(torch.sum(sig2, dim=1, keepdim=True)).sum()
    loss2 = torch.sum(inf.real ** 2 + inf.imag ** 2)

    # ---- debug: 输出 raw_grad 的能量（观察 alpha 是否合适）----
    if debug:
        raw_grad1_energy = (grad1.real ** 2 + grad1.imag ** 2).mean().item()
        raw_grad2_energy = (grad2.real ** 2 + grad2.imag ** 2).mean().item()
        print(f"[iter_UE_ZF][debug] raw_grad_energy(main)={raw_grad1_energy:.6e}, pen={raw_grad2_energy:.6e}")

    # 归一化/限幅
    raw_grad_pow = raw_grad.real ** 2 + raw_grad.imag ** 2
    avg_pow = raw_grad_pow.mean(dim=1, keepdim=True)
    ue_max = torch.as_tensor(UE_max_power, dtype=avg_pow.dtype, device=avg_pow.device)
    amp = torch.where(ue_max > avg_pow, torch.ones_like(avg_pow), torch.sqrt(ue_max / avg_pow))

    # 反传
    back_signal = amp * raw_grad.conj()
    back_received_signal, all_back_signals = sim.backward_transmission(back_signal)

    if calc_grad_proj:
        # 伪逆近似
        all_back_signals = sim.calc_pinv(back_received_signal, all_weights)

    # P 的梯度
    P_sqrt_grad = sim.ref_signal * back_received_signal / UE_alpha
    P_sqrt_grad = torch.sum(P_sqrt_grad, dim=1).real
    P_grad = 0.5 * P_sqrt_grad / torch.sqrt(sim.P)

    # φ 的梯度
    all_back_signals = [s.conj() / UE_alpha for s in all_back_signals]
    all_phi_grads = [torch.sum(bs * fs.conj(), dim=1) for bs, fs in zip(all_back_signals, all_forward_signals)]

    # ---- debug: 输出 P 梯度和 phi 梯度的能量 ----
    if debug:
        P_grad_energy = (P_grad ** 2).mean().item()
        phi_grad_energies = [(g.real ** 2 + g.imag ** 2).mean().item() for g in all_phi_grads]
        phi_grad_energy_avg = sum(phi_grad_energies) / len(phi_grad_energies)
        print(f"[iter_UE_ZF][debug] P_grad_energy={P_grad_energy:.6e}")
        print(f"[iter_UE_ZF][debug] phi_grad_energy(avg over layers)={phi_grad_energy_avg:.6e}")
        # for layer_idx, energy in enumerate(phi_grad_energies):
        #     print(f"[iter_UE_ZF][debug]   layer {layer_idx}: phi_grad_energy={energy:.6e}")

    return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2


def iter_BS_ZF(sim: StackedSurface,
               penalty_weight: float,
               UE_max_power: float,
               UE_alpha: float,
               calc_grad_proj: bool = False,
               *,
               only_eval: bool = False,
               debug: bool = False):
    """
    only_eval=True: 仅计算 rate/signal/inf，不做反传与梯度计算
    debug=True: 打印梯度能量和 raw grad 的摘要
    """
    # SIM transmit ref signal
    clean_outputs, noisy_outputs, all_forward_signals, all_weights = sim.forward_transmission(sim.ref_signal)
    rate, signal_power, inf_power = calc_rate(clean_outputs, sim.ref_signal, sim.sigma)

    # ---- debug 输出（摘要：按用户聚合）----
    if debug:
        sig_sum = signal_power.sum(dim=1)
        inf_sum = inf_power

        def _summ(v):
            return float(v.min().item()), float(v.mean().item()), float(v.max().item())

        smin, smean, smax = _summ(sig_sum)
        imin, imean, imax = _summ(inf_sum)
        print(f"[iter_BS_ZF][debug] signal_power(sum_T) min/mean/max = {smin:.3e}/{smean:.3e}/{smax:.3e}")
        print(f"[iter_BS_ZF][debug]   inf_power(sum_T) min/mean/max = {imin:.3e}/{imean:.3e}/{imax:.3e}")

    # 仅评估
    if only_eval:
        return None, None, rate, signal_power, inf_power, 0.

    # ===== 梯度计算 =====
    noisy_signal, _ = decompose(noisy_outputs, sim.ref_signal)
    sig2 = noisy_signal.real * noisy_signal.real + noisy_outputs.imag * noisy_outputs.imag
    transmit_pow = 1 / sig2
    amp = torch.where(UE_max_power > transmit_pow, 1, torch.sqrt(UE_max_power / transmit_pow))
    raw_grad = sim.ref_signal / noisy_signal
    loss1 = torch.log(torch.sum(sig2, dim=1, keepdim=True)).sum()
    print(loss1)

    # ---- debug: 输出 raw_grad 的能量 ----
    if debug:
        raw_grad_energy = (raw_grad.real ** 2 + raw_grad.imag ** 2).mean().item()
        raw_grad_max = (raw_grad.real ** 2 + raw_grad.imag ** 2).max().item()
        print(f"[iter_BS_ZF][debug] raw_grad_energy(mean)={raw_grad_energy:.6e}, max={raw_grad_max:.6e}")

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
    loss2 = torch.sum(inf.real ** 2 + inf.imag ** 2)
    print(loss1, loss2, loss1 - penalty_weight * loss2)
    grad_pen = inf @ sim.ref_signal * penalty_weight
    _, _, all_phi_pen, _ = sim.forward_transmission(grad_pen)

    all_phi_grads = []
    for bs, fs, ps in zip(all_back_signals, all_forward_signals, all_phi_pen):
        fs = fs - ps
        all_phi_grads.append(torch.sum(bs * fs.conj(), dim=1))

    # ---- debug: 输出 P 梯度和 phi 梯度的能量 ----
    if debug:
        P_grad_energy = (P_grad ** 2).mean().item()
        phi_grad_energies = [(g.real ** 2 + g.imag ** 2).mean().item() for g in all_phi_grads]
        phi_grad_energy_avg = sum(phi_grad_energies) / len(phi_grad_energies)
        print(f"[iter_BS_ZF][debug] P_grad_energy={P_grad_energy:.6e}")
        print(f"[iter_BS_ZF][debug] phi_grad_energy(avg over layers)={phi_grad_energy_avg:.6e}")
        for layer_idx, energy in enumerate(phi_grad_energies):
            print(f"[iter_BS_ZF][debug]   layer {layer_idx}: phi_grad_energy={energy:.6e}")

    return P_grad, all_phi_grads, rate, signal_power, inf_power, loss1 - penalty_weight * loss2