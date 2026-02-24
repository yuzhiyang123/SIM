from dataclasses import dataclass, field
import numpy as np

@dataclass
class StackSurfaceConfig:
    """Configuration for stacked surfaces setup."""
    atoms_num: int = 64
    layers: int = 5
    light_frequency: float = 28e9  # Hz, frequency of EM
    Pt_dbm: float = 20  # transmit power in dBm
    C_0: float = -35  # dB
    d_r_high: float = 250  # m
    d_r_low: float = 100  # m
    high: float = 10  # m
    alpha: float = 3.5
    # sigma: float = 10 ** (-104 / 10) / 1000  # noise power -104 dBm
    # sigma_back: float = 10 ** (-104 / 10) / 1000  # noise power -104 dBm
    # sigma: float = 10 ** (-44 / 10) / 1000  # noise power -104 dBm
    # sigma_back: float = 10 ** (-44 / 10) / 1000  # noise power -104 dBm
    sigma: float = 0
    sigma_back: float = 0
    ref_signal: str = 'DFT'

    # Grad method
    optimizer_name: str = 'sgd'  # 使用最简单的 SGD（即 vanilla gradient descent）
    penalty_weight: float = 50 # 10 for UE-ZF
    UE_max_power: float = 0.1
    UE_alpha: float = 0.1
    calc_grad_proj: bool = False
    M: int = 3
    rho: float = 1.0  # Channel correlation for time-varying experiments (default: static)
    rho_theta: float = 0.0
    P_paths: int = 3

    # Running
    dry_run: bool = True
    WMSE: bool = False
    UE_ZF: bool = True
    num_iter: int = 10
    num_exp: int = 10


    # Derived quantities
    atoms_row_max: float = field(init=False)
    light_lambda: float = field(init=False)
    D_t: float = field(init=False)
    atoms_area: float = field(init=False)
    r: float = field(init=False)
    d: float = field(init=False)
    Pt: float = field(init=False)
    optimizer: dict = field(init=False)

    def __post_init__(self):
        # Derived calculations
        self.atoms_row_max = np.sqrt(self.atoms_num)
        self.light_lambda = 3e8 / self.light_frequency
        self.D_t = 20 * self.light_lambda
        self.atoms_area = np.square(self.light_lambda) / 4
        self.r = self.light_lambda / 2
        self.d = self.D_t / self.layers
        self.Pt = 10 ** (self.Pt_dbm / 10) / 1000  # transmit power (W)
        
        # 优化器配置：显式支持 lr_P 和 lr_phi 两个独立学习率
        self.optimizer = {
            'name': self.optimizer_name, 
            'lr_phi': 0.8,   # phi 的学习率
            'lr_P': 0.08     # P 的学习率
        }
        
        name = self.optimizer_name.lower()
        if name in ["momentum", "sgdm", "nesterov", "nag"]:
            self.optimizer['momentum'] = 0.9
        elif name == "rmsprop":
            self.optimizer.update({'beta': 0.9, 'eps': 1e-8, 'weight_decay': 0.0})
        elif name in ["adam", "adamw"]:
            self.optimizer.update({'beta1': 0.9, 'beta2': 0.999, 'eps': 1e-8, 'weight_decay': 0.0})

if __name__ == "__main__":
    config = StackSurfaceConfig()
    print(config)
