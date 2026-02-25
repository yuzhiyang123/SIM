import torch

def _zeros_like_list(xs):
    return [torch.zeros_like(x) for x in xs]

class _BaseOpt:
    def __init__(self, model, lr_phi, lr_P):
        self.lr_phi = lr_phi
        self.lr_P = lr_P
        self.init_state(model)

    def init_state(self, model):
        pass

    def step(self, model, P_grad, phis_grad):
        raise NotImplementedError

# --- SGD（vanilla） ---
class _SGD(_BaseOpt):
    def step(self, model, P_grad, phis_grad):
        P_update = model.P + self.lr_P * P_grad
        model.P = model.update_P(P_update)
        for i in range(model.layers):
            phi_update = model.phis[i] + self.lr_phi * phis_grad[i]
            model.phis[i] = model.update_phi(phi_update)
            # print(torch.mean(model.phis[i].abs()))

# --- SGD with Momentum ---
class _Momentum(_BaseOpt):
    def __init__(self, model, lr_phi, lr_P, momentum=0.9, nesterov=False):
        self.momentum = momentum
        self.nesterov = nesterov
        super().__init__(model, lr_phi, lr_P)

    def init_state(self, model):
        self.vP = torch.zeros_like(model.P)
        self.vphis = _zeros_like_list(model.phis)

    def step(self, model, P_grad, phis_grad):
        self.vP = self.momentum * self.vP + self.lr_P * P_grad
        if self.nesterov:
            P_update = model.P + self.momentum * self.vP + self.lr_P * P_grad
        else:
            P_update = model.P + self.vP
        model.P = model.update_P(P_update)

        for i in range(model.layers):
            self.vphis[i] = self.momentum * self.vphis[i] + self.lr_phi * phis_grad[i]
            if self.nesterov:
                phi_update = model.phis[i] + self.momentum * self.vphis[i] + self.lr_phi * phis_grad[i]
            else:
                phi_update = model.phis[i] + self.vphis[i]
            model.phis[i] = model.update_phi(phi_update)

# --- RMSProp ---
class _RMSProp(_BaseOpt):
    def __init__(self, model, lr_phi, lr_P, beta=0.9, eps=1e-8, weight_decay=0.0):
        self.beta = beta
        self.eps = eps
        self.weight_decay = weight_decay
        super().__init__(model, lr_phi, lr_P)

    def init_state(self, model):
        self.sP = torch.zeros_like(model.P)
        self.sphis = _zeros_like_list(model.phis)

    def step(self, model, P_grad, phis_grad):
        if self.weight_decay:
            P_grad = P_grad + self.weight_decay * model.P
            phis_grad = [g + self.weight_decay * w for g, w in zip(phis_grad, model.phis)]

        self.sP = self.beta * self.sP + (1 - self.beta) * (P_grad ** 2)
        P_update = model.P + self.lr_P * P_grad / (torch.sqrt(self.sP) + self.eps)
        model.P = model.update_P(P_update)

        for i in range(model.layers):
            self.sphis[i] = self.beta * self.sphis[i] + (1 - self.beta) * (phis_grad[i] ** 2)
            phi_update = model.phis[i] + self.lr_phi * phis_grad[i] / (torch.sqrt(self.sphis[i]) + self.eps)
            model.phis[i] = model.update_phi(phi_update)

# --- Adam ---
class _Adam(_BaseOpt):
    def __init__(self, model, lr_phi, lr_P, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        super().__init__(model, lr_phi, lr_P)

    def init_state(self, model):
        self.mP = torch.zeros_like(model.P)
        self.vP = torch.zeros_like(model.P)
        self.mphis = _zeros_like_list(model.phis)
        self.vphis = _zeros_like_list(model.phis)

    def step(self, model, P_grad, phis_grad):
        self.t += 1
        if self.weight_decay:
            P_grad = P_grad + self.weight_decay * model.P
            phis_grad = [g + self.weight_decay * w for g, w in zip(phis_grad, model.phis)]

        self.mP = self.beta1 * self.mP + (1 - self.beta1) * P_grad
        self.vP = self.beta2 * self.vP + (1 - self.beta2) * (P_grad ** 2)
        mPhat = self.mP / (1 - self.beta1 ** self.t)
        vPhat = self.vP / (1 - self.beta2 ** self.t)
        P_update = model.P + self.lr_P * mPhat / (torch.sqrt(vPhat) + self.eps)
        model.P = model.update_P(P_update)

        for i in range(model.layers):
            self.mphis[i] = self.beta1 * self.mphis[i] + (1 - self.beta1) * phis_grad[i]
            self.vphis[i] = self.beta2 * self.vphis[i] + (1 - self.beta2) * (phis_grad[i] ** 2)
            mhat = self.mphis[i] / (1 - self.beta1 ** self.t)
            vhat = self.vphis[i] / (1 - self.beta2 ** self.t)
            phi_update = model.phis[i] + self.lr_phi * mhat / (torch.sqrt(vhat) + self.eps)
            model.phis[i] = model.update_phi(phi_update)

# --- AdamW ---
class _AdamW(_Adam):
    def __init__(self, model, lr_phi, lr_P, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01):
        super().__init__(model, lr_phi, lr_P, beta1, beta2, eps, weight_decay)

    def step(self, model, P_grad, phis_grad):
        super().step(model, P_grad, phis_grad)
        if self.weight_decay:
            model.P = model.update_P(model.P * (1 - self.lr_P * self.weight_decay))
            for i in range(model.layers):
                model.phis[i] = model.update_phi(model.phis[i] * (1 - self.lr_phi * self.weight_decay))

