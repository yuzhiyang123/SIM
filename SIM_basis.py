import numpy as np
from math import ceil, sqrt
import os

import torch
from scipy.linalg import sqrtm
from optimizer import _Adam, _AdamW, _SGD, _Momentum, _RMSProp
from utils import get_path_loss


class StackedSurface(object):
    def __init__(self, in_dict):
        required_params = ['r', 'd', 'atoms_num', 'layers', 'light_lambda', 'atoms_row_max',
                           'M', 'sigma', 'sigma_back', 'Pt', 'atoms_area', 'D_t',
                           'd_r_low', 'd_r_high', 'high', 'C_0', 'alpha', 'rho_theta', 'P_paths']
        for name in required_params:
            if name in in_dict:
                setattr(self, name, in_dict[name])
        if 'rho' in in_dict:
            self.rho = in_dict['rho']
            self.sqrt_one_minus_rho2 = sqrt(1 - self.rho**2)
        else:
            self.rho, self.sqrt_one_minus_rho2 = 1, 0

        if self.M == 4:
            self.pos = [[0.25, 0.25], [0.25, -0.25], [-0.25, 0.25], [-0.25, -0.25]]
        elif self.M == 8:
            self.pos = [[0.25, 0.25], [0.25, -0.25], [-0.25, 0.25], [-0.25, -0.25],
                        [0.25, 0.75], [0.25, -0.75], [-0.25, 0.75], [-0.25, -0.75]]
        elif self.M == 9:
            self.pos = [[0.5, 0.5], [0, 0.5], [-0.5, 0.5], [0.5, 0], [0, 0],
                        [-0.5, 0], [0.5, -0.5], [0, -0.5], [-0.5, -0.5]]
        else:
            self.pos = []
            for i in range(self.M):
                a = i - (self.M + 1) / 2
                self.pos.append([a / 2, 0])
        self.w = self.get_weight_between_layers()
        self.w0 = self.get_weight_first_layer()
        self.RIS_loc = self.get_ris_loc()

        # Init
        self.P, self.phis, self.G = (torch.empty(self.M, dtype=torch.float),
                                     [torch.empty(self.atoms_num, dtype=torch.cfloat)] * self.layers,
                                     torch.empty(self.M, self.atoms_num, dtype=torch.cfloat))
        self.R_Tx = torch.from_numpy(sqrtm(self.get_related_matrix(self.atoms_num))).to(torch.cfloat)
        self.pl = None
        self.theta_xy = None
        self.theta_z = None
        self.path_gain = None
        self._opt = None
        self._rng_np = np.random.default_rng(42)
        self._rng_channel = torch.Generator()
        self._rng_noise = torch.Generator()
        # self.reset_exp()
        self.optimizer = in_dict['optimizer']
        self.set_optimizer(in_dict['optimizer'])
        if in_dict['ref_signal'] == 'DFT':
            self.ref_signal = self.get_DFT_matrix()
        elif in_dict['ref_signal'] == 'identity':
            self.ref_signal = self.get_identical_matrix()
        else:
            raise NotImplementedError

    """
    stack metasurfaces part
    """

    def init_stack_ris_coef(self):
        phis = []
        for _ in range(self.layers):
            phi = self._rng_np.random(self.atoms_num) * 2 * np.pi
            phi = np.exp(1j * phi)
            phi = torch.from_numpy(phi).to(torch.cfloat)
            phi2 = self._rng_np.random(self.atoms_num)
            phi2 = torch.from_numpy(phi2).to(torch.cfloat)
            phis.append(phi*phi2)
        return phis

    def get_distance_atom_same_layer(self, a, b):
        """
        :param a: location of first atom shape(-1)
        :param b: location of second atom shape(-1)
        :return: distance of atoms in same layer
        """
        return self.r * np.linalg.norm(a - b)

    def get_distance_atom_diff_layer(self, a, b):
        """
        :param a: location of first atom shape(-1)
        :param b: location of second atom shape(-1)
        :return: distance of atoms of diff layer
        """
        r_mm = self.get_distance_atom_same_layer(a, b)
        return np.sqrt(np.square(r_mm) + np.square(self.d))

    def get_distance_atom_first_layer(self, a, b):
        """
        get distance between first surface and data stream
        :param a: location of atom in first surface (2,)
        :param b: s-th data stream, int
        :return:
        """
        r_ms = np.sqrt(
            np.square((a[1] - (self.atoms_row_max + 1) / 2) * self.r - self.pos[b-1][0] * self.light_lambda)
            + np.square((a[0] - (self.atoms_row_max + 1) / 2) * self.r - self.pos[b-1][1] * self.light_lambda)
            + np.square(self.d)
        )
        return r_ms

    def get_w_between_atoms(self, a, b):
        r_l_mm = self.get_distance_atom_diff_layer(a, b)
        return self.cal_wave_propagation(r_l_mm)

    def get_w_first_layer(self, a, b):
        r_l_mm = self.get_distance_atom_first_layer(a, b)
        return self.cal_wave_propagation(r_l_mm)

    def cal_wave_propagation(self, r_l_mm):
        # w = self.light_lambda / (4 * np.pi * r_l_mm) * np.exp(- 1j * 2 * np.pi * r_l_mm / self.light_lambda)
        # w = 1 / (np.sqrt(4 * np.pi) * r_l_mm) * np.exp(- 1j * 2 * np.pi * r_l_mm / self.light_lambda)
        w = self.d / np.square(r_l_mm) * (1 / 2 / np.pi / r_l_mm - 1j / self.light_lambda) * \
            np.exp(1j * 2 * np.pi * r_l_mm / self.light_lambda) * self.atoms_area
        return w

    def get_weight_between_layers(self):
        w = np.zeros((self.atoms_num, self.atoms_num), dtype='complex64')
        for i in range(self.atoms_num):
            for j in range(self.atoms_num):
                w[i, j] = self.get_w_between_atoms(self.get_index_of_atom(i), self.get_index_of_atom(j))
        return torch.from_numpy(w).to(torch.cfloat)

    def get_weight_first_layer(self):
        w = np.zeros((self.atoms_num, self.M), dtype='complex64')
        for i in range(self.atoms_num):
            for j in range(self.M):
                w[i, j] = self.get_w_first_layer(self.get_index_of_atom(i), j+1)
        return torch.from_numpy(w).to(torch.cfloat)

    def get_index_of_atom(self, n):
        return np.array([ceil((n + 1) / self.atoms_row_max), n % self.atoms_row_max + 1])

    def get_related_matrix(self, num):
        R = np.zeros((num, num))
        for i in range(num):
            for j in range(num):
                temp = np.sinc(
                    2 * self.get_distance_atom_same_layer(
                        self.get_index_of_atom(i), self.get_index_of_atom(j)) / self.light_lambda
                )
                # Digital accuracy correction
                # if temp < 1e-10:
                #     R[i, j] = 0
                # else:
                #     R[i, j] = temp
                R[i, j] = temp
        return R

    def get_ris_loc(self):
        w = torch.zeros(self.atoms_num, 3, dtype=torch.float)
        for i in range(self.atoms_num):
            a = self.get_index_of_atom(i)
            w[i, 1] = (a[0] - (self.atoms_row_max + 1) / 2)
            w[i, 2] = (a[1] - (self.atoms_row_max + 1) / 2)
        return w

    def get_array_response_batch(self, theta_xy, theta_z):
        """
        Compute array response for batch of angles.
        theta_xy, theta_z: shape (batch,)
        """
        # Compute wave vectors for all angles
        k_vectors = torch.stack([
            torch.sin(theta_z) * torch.cos(theta_xy),
            torch.sin(theta_z) * torch.sin(theta_xy),
            torch.cos(theta_z)
        ], dim=1) * np.pi  # shape (batch, 3)
        # Compute phase: (batch, M)
        phase = k_vectors @ self.RIS_loc.T
        return torch.exp(1j * phase)  # shape (batch, atoms)

    # def reset_G(self):
    #     self.pl = get_path_loss(self.M, self.d_r_low, self.d_r_high, self.high,
    #                             self.C_0, self.alpha, self.D_t, self.light_lambda, self._rng_np)
    #     self.pl = np.diag(np.sqrt(self.pl)) * 1e6
    #     self.pl = torch.from_numpy(self.pl).to(torch.cfloat)
    #     self.Releigh_G = torch.randn(
    #         (self.M, self.atoms_num),
    #         dtype=torch.cfloat,
    #         generator=self._rng_channel
    #     )
    #     self.G = self.pl @ self.Releigh_G @ self.R_Tx
    #
    # def render_G(self):
    #     new_G = torch.randn(
    #         (self.M, self.atoms_num),
    #         dtype=torch.cfloat,
    #         generator=self._rng_channel
    #     )
    #     self.Releigh_G = self.Releigh_G * self.rho + new_G * self.sqrt_one_minus_rho2
    #     self.G = self.pl @ self.Releigh_G @ self.R_Tx

    def reset_G(self):
        # 大尺度衰落保持不变
        self.pl = get_path_loss(self.M, self.d_r_low, self.d_r_high, self.high,
                                self.C_0, self.alpha, self.D_t, self.light_lambda, self._rng_np)
        self.pl = np.diag(np.sqrt(self.pl)) * 1e8
        self.pl = torch.from_numpy(self.pl).to(torch.cfloat)

        # 初始化多径角度
        self.theta_xy = torch.tensor(
            self._rng_np.uniform(-np.pi * 2 / 3, np.pi * 2 / 3, size=(self.M * self.P_paths,)),
            dtype=torch.float32
        )
        self.theta_z = torch.tensor(
            self._rng_np.uniform(np.pi / 6, np.pi, size=(self.M * self.P_paths,)),
            dtype=torch.float32
        )
        A = self.get_array_response_batch(self.theta_xy, self.theta_z).view(self.M, self.P_paths, self.atoms_num)

        # 初始化多径增益
        self.path_gain = torch.randn((self.M, self.P_paths, 1), dtype=torch.cfloat,
                                 generator=self._rng_channel) / np.sqrt(self.P_paths)

        # 合成 RIS-UE 信道
        H_RIS_UE = torch.sum(self.path_gain * A, dim=1)
        self.G = self.pl @ H_RIS_UE

    def render_G(self):
        # 角度微扰，模拟慢速运动
        delta_xy = torch.tensor(
            self._rng_np.normal(0, self.rho_theta, size=(self.atoms_num, self.P_paths)),
            dtype=torch.float32
        )
        delta_z = torch.tensor(
            self._rng_np.normal(0, self.rho_theta, size=(self.atoms_num, self.P_paths)),
            dtype=torch.float32
        )

        # 更新角度并限制范围
        self.theta_xy = torch.clamp(self.theta_xy + delta_xy, -np.pi * 2 / 3, np.pi * 2 / 3)
        self.theta_z = torch.clamp(self.theta_z + delta_z, np.pi / 6, np.pi)

        # 重新计算阵列响应
        A = self.get_array_response_batch(self.theta_xy, self.theta_z).view(self.M, self.P_paths, self.atoms_num)

        # 更新多径增益 (时间相关性)
        alpha_new = (self.rho * self.path_gain +
                     self.sqrt_one_minus_rho2 * torch.randn((self.atoms_num, self.P_paths, 1),
                                                            dtype=torch.cfloat,
                                                            generator=self._rng_channel))
        self.path_gain = alpha_new

        # 合成 RIS-UE 信道
        H_RIS_UE = torch.sum(self.path_gain * A, dim=1)
        self.G = self.pl @ H_RIS_UE

    def reset_exp(self, seed=42):
        self._rng_np = np.random.default_rng(seed)
        self._rng_channel.manual_seed(seed)
        self._rng_noise.manual_seed(seed)
        # np.random.seed(seed)
        self.P = torch.ones(self.M,) * (self.Pt / self.M)
        self.phis = self.init_stack_ris_coef()
        self.reset_G()
        self._opt.init_state(self)

    def get_DFT_matrix(self, unitary: bool = True, sign: int = -1):
        k = torch.arange(self.M, dtype=torch.float32).view(-1, 1)  # (M,1)
        n = torch.arange(self.M, dtype=torch.float32).view(1, -1)  # (1,M)
        ang = 2 * np.pi * (k @ n) / self.M
        W = torch.exp(1j * sign * ang).to(torch.cfloat)
        if unitary:
            W = W / torch.sqrt(torch.tensor(self.M, dtype=torch.float32))
        return W

    def get_identical_matrix(self):
        return torch.eye(self.M, dtype=torch.cfloat)

    """
    transmission_part
    """
    def forward_transmission(self, signal):
        """
        get output of transmit stack surfaces
        :param signal: torch.cfloat with shape (self.M, T)
        :return: matrix of stack surfaces
        """
        P = torch.diag_embed(torch.sqrt(self.P)).to(dtype=torch.complex64)
        signal = P @ signal

        all_weights = []
        weight = self.w0
        all_signals = [weight @ signal]
        for i in range(self.layers):
            weight = torch.diag_embed(self.phis[i]) @ weight
            all_weights.append(weight)
            if i < self.layers - 1:
                weight = self.w @ weight
                all_signals.append(weight @ signal)
        output = self.G @ weight @ signal
        noisy_output = output + torch.randn(
            output.shape, dtype=torch.cfloat, generator=self._rng_noise
        ) * self.sigma
        return output, noisy_output, all_signals, all_weights

    def backward_transmission(self, signal):
        """
        get output of transmit stack surfaces
        :param signal: torch.cfloat with shape (self.M, T)
        :return: matrix of stack surfaces
        """
        signal = signal.T
        signal = signal @ self.G
        all_signals = [signal.T]
        for i in reversed(range(self.layers)):
            ris_gain = torch.diag_embed(self.phis[i])
            if i == 0:
                signal = signal @ ris_gain @ self.w0
                signal = signal + torch.randn(
                    signal.shape, dtype=torch.cfloat, generator=self._rng_noise
                ) * self.sigma_back
            else:
                signal = signal @ ris_gain @ self.w
                all_signals.append(signal.T)
        return signal.T, reversed(all_signals)

    def calc_pinv(self, start_signal, all_weights):
        all_signals = []
        for i in range(self.layers):
            weight_inv = torch.linalg.pinv(all_weights[i])
            signal = weight_inv.T @ start_signal
            all_signals.append(signal)
        return all_signals

    '''
    Gradient related
    '''
    @staticmethod
    def calc_grad_diag(before_mat, after_grad):
        grad = after_grad * before_mat.conj()
        return grad.sum(dim=1)

    def calc_grad(self, ori_transmitted_signal, backward_final_signal, forward_calc_results, backward_calc_results):
        P_sqrt_grad = self.calc_grad_diag(ori_transmitted_signal, backward_final_signal.conj())
        P_grad = P_sqrt_grad.real / (2 * torch.sqrt(self.P))
        phis_grad = []
        for f, b in zip(forward_calc_results, backward_calc_results):
            phis_grad.append(self.calc_grad_diag(f, b.conj()))
        return P_grad, phis_grad

    def update_P(self, P):
        P = torch.clamp(P, min=1e-3)
        P_sum = torch.sum(P)
        P = P * (self.Pt / (P_sum + 1e-12))
        return P

    @staticmethod
    def update_phi(phi):
        phi_abs = phi.abs()
        return torch.where(phi_abs > 1, phi / phi_abs, phi)

    def set_optimizer(self, opt_dict):
        name = opt_dict.get("name", "sgd").lower()
        lr_phi = opt_dict.get("lr_phi", 1e-2)
        lr_P = opt_dict.get("lr_P", 1e-2)
        kwargs = {k: v for k, v in opt_dict.items() if k not in ("name", "lr_phi", "lr_P")}

        if name == "sgd":
            self._opt = _SGD(self, lr_phi, lr_P)
        elif name in ["momentum", "sgdm"]:
            self._opt = _Momentum(self, lr_phi, lr_P, **kwargs)
        elif name in ["nesterov", "nag"]:
            self._opt = _Momentum(self, lr_phi, lr_P, nesterov=True, **kwargs)
        elif name == "rmsprop":
            self._opt = _RMSProp(self, lr_phi, lr_P, **kwargs)
        elif name == "adam":
            self._opt = _Adam(self, lr_phi, lr_P, **kwargs)
        elif name == "adamw":
            self._opt = _AdamW(self, lr_phi, lr_P, **kwargs)
        else:
            raise ValueError(f"unknown optimizer: {name}")

    def optimizer_step(self, P_grad, phis_grad):
        if self._opt is None:
            raise RuntimeError("call set_optimizer(...) first")
        self._opt.step(self, P_grad, phis_grad)

    def save_state(self, path: str):
        """
        保存当前仿真状态（含 RNG 和优化器状态）。
        - 配置：核心几何/物理/优化器/参考信号等
        - 状态：P, phis, G, pl, R_Tx, w, w0, theta_xy, theta_z, path_gain, RIS_loc (+ 兼容 Releigh_G)
        - RNG：独立 numpy/torch 生成器状态
        """
        import os, torch, numpy as np
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        # ---- 配置打包 ----
        cfg_keys = [
            'r', 'd', 'atoms_num', 'layers', 'light_lambda', 'atoms_row_max', 'M',
            'sigma', 'sigma_back', 'Pt', 'atoms_area', 'D_t', 'd_r_low', 'd_r_high',
            'high', 'C_0', 'alpha', 'rho_theta', 'P_paths', 'optimizer'
        ]
        cfg = {k: getattr(self, k) for k in cfg_keys if hasattr(self, k)}
        cfg['rho'] = getattr(self, 'rho', 1)

        # ref_signal 标记
        try:
            is_dft = torch.allclose(self.get_DFT_matrix(), self.ref_signal)
        except Exception:
            is_dft = False
        cfg['ref_signal'] = 'DFT' if is_dft else 'identity'

        # 统一搬 CPU
        def to_cpu(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu()
            return x

        # ---- 状态打包 ----
        state = {
            "P": to_cpu(getattr(self, "P", None)),
            "phis": [to_cpu(p) for p in getattr(self, "phis", [])] if getattr(self, "phis", None) is not None else None,
            "G": to_cpu(getattr(self, "G", None)),
            "pl": to_cpu(getattr(self, "pl", None)),
            "R_Tx": to_cpu(getattr(self, "R_Tx", None)),
            "w": to_cpu(getattr(self, "w", None)),
            "w0": to_cpu(getattr(self, "w0", None)),
            "theta_xy": to_cpu(getattr(self, "theta_xy", None)),
            "theta_z": to_cpu(getattr(self, "theta_z", None)),
            "path_gain": to_cpu(getattr(self, "path_gain", None)),
            "RIS_loc": to_cpu(getattr(self, "RIS_loc", None)),
        }
        # 兼容：若类里仍存在 Releigh_G，则一并保存
        if hasattr(self, "Releigh_G"):
            state["Releigh_G"] = to_cpu(getattr(self, "Releigh_G"))

        # ---- RNG 状态 ----
        rng_pkg = {
            "np_bitgen_type": (type(self._rng_np.bit_generator).__name__ if getattr(self, "_rng_np", None) else None),
            "np_state": (self._rng_np.bit_generator.state if getattr(self, "_rng_np", None) else None),
            "torch_channel_state": (self._rng_channel.get_state() if getattr(self, "_rng_channel", None) else None),
            "torch_noise_state": (self._rng_noise.get_state() if getattr(self, "_rng_noise", None) else None),
            # 可选：保存 seed（若有）
            "seed": getattr(self, "seed", None),
        }

        pkg = {
            "version": 2,  # 升级版本号，表示包含 rho_theta/P_paths/angles/paths 等
            "config": cfg,
            "state": state,
            "rng": rng_pkg,
            "optimizer_state": (
                self._opt.state_dict() if getattr(self, "_opt", None) and hasattr(self._opt, "state_dict") else None
            ),
        }
        torch.save(pkg, path)

    @classmethod
    def load_state(cls, path: str, map_location: str | None = None,
                   override_in_dict: dict | None = None, strict: bool = True):
        """
        读取并恢复仿真状态（含 RNG / 优化器）。
        - map_location: 传 'cpu' 可强制加载到 CPU
        - override_in_dict: 覆盖部分配置（例如替换 sigma 等）
        - strict: 关键 shape 不匹配时是否抛错
        返回：恢复好的 StackedSurface 实例
        """
        import torch, numpy as np
        pkg = torch.load(path, map_location=map_location or 'cpu')
        if "config" not in pkg or "state" not in pkg:
            raise RuntimeError("checkpoint 缺少必要字段(config/state)")

        saved_cfg = pkg["config"]
        load_cfg = dict(saved_cfg)
        if override_in_dict:
            load_cfg.update(override_in_dict)

        # 构造实例
        obj = cls(load_cfg)

        # ---- 恢复张量/状态 ----
        S = pkg["state"]

        # 基础张量
        if S.get("P") is not None:
            obj.P = S["P"].to(dtype=torch.float32)
        if S.get("phis") is not None:
            obj.phis = [t.to(dtype=torch.cfloat) for t in S["phis"]]
        if S.get("G") is not None:
            obj.G = S["G"].to(dtype=torch.cfloat)
        if S.get("pl") is not None:
            obj.pl = S["pl"].to(dtype=torch.cfloat)
        if S.get("R_Tx") is not None:
            obj.R_Tx = S["R_Tx"].to(dtype=torch.cfloat)
        if S.get("w") is not None:
            obj.w = S["w"].to(dtype=torch.cfloat)
        else:
            obj.w = obj.get_weight_between_layers()
        if S.get("w0") is not None:
            obj.w0 = S["w0"].to(dtype=torch.cfloat)
        else:
            obj.w0 = obj.get_weight_first_layer()

        # 角度/路径/位置（保持原 dtype，若是张量则按实数/复数合理化）
        if S.get("theta_xy") is not None:
            obj.theta_xy = S["theta_xy"].to(dtype=torch.float32) if isinstance(S["theta_xy"], torch.Tensor) else S[
                "theta_xy"]
        if S.get("theta_z") is not None:
            obj.theta_z = S["theta_z"].to(dtype=torch.float32) if isinstance(S["theta_z"], torch.Tensor) else S[
                "theta_z"]
        if S.get("path_gain") is not None:
            # path_gain 可能为复数张量
            if isinstance(S["path_gain"], torch.Tensor):
                obj.path_gain = S["path_gain"].to(
                    dtype=torch.cfloat if torch.is_complex(S["path_gain"]) else torch.float32)
            else:
                obj.path_gain = S["path_gain"]
        if S.get("RIS_loc") is not None:
            obj.RIS_loc = S["RIS_loc"]

        # 兼容：Releigh_G 若存在则恢复
        if S.get("Releigh_G") is not None:
            obj.Releigh_G = S["Releigh_G"].to(dtype=torch.cfloat)

        # ---- 形状检查（在 strict=True 时）----
        def _shape(x):
            return tuple(x.shape) if isinstance(x, torch.Tensor) else None

        expect = {
            "P": (obj.M,),
            "G": (obj.M, obj.atoms_num),
            "pl": (obj.M, obj.M),
            "R_Tx": (obj.atoms_num, obj.atoms_num),
            "w": (obj.atoms_num, obj.atoms_num),
            "w0": (obj.atoms_num, obj.M),
        }
        for k, shp in expect.items():
            if S.get(k) is not None and _shape(getattr(obj, k)) != shp and strict:
                raise ValueError(f"shape mismatch for {k}: {_shape(getattr(obj, k))} vs expected {shp}")

        # ---- RNG 恢复 ----
        R = pkg.get("rng", {})
        obj.seed = R.get("seed", None)

        # numpy 独立 RNG
        if R.get("np_state") is not None:
            bitgen_name = R.get("np_bitgen_type", "PCG64")
            try:
                BitGen = getattr(np.random, bitgen_name)
                obj._rng_np = np.random.Generator(BitGen())
                obj._rng_np.bit_generator.state = R["np_state"]
            except Exception:
                obj._rng_np = np.random.default_rng(int(obj.seed) if obj.seed is not None else 42)
        else:
            obj._rng_np = np.random.default_rng(int(obj.seed) if obj.seed is not None else 42)

        # 两个 torch 独立 RNG
        obj._rng_channel = torch.Generator()
        if R.get("torch_channel_state") is not None:
            obj._rng_channel.set_state(R["torch_channel_state"])
        else:
            obj._rng_channel.manual_seed(int(obj.seed) + 1000 if obj.seed is not None else 1000)

        obj._rng_noise = torch.Generator()
        if R.get("torch_noise_state") is not None:
            obj._rng_noise.set_state(R["torch_noise_state"])
        else:
            obj._rng_noise.manual_seed(int(obj.seed) + 2000 if obj.seed is not None else 2000)

        # ---- 优化器状态 ----
        try:
            if pkg.get("optimizer_state") and getattr(obj, "_opt", None) and hasattr(obj._opt, "load_state_dict"):
                obj._opt.load_state_dict(pkg["optimizer_state"])
        except Exception:
            pass

        return obj

