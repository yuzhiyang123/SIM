import numpy as np
from math import ceil
from scipy.linalg import sqrtm
from old_code.utils import iter_water_filling


class StackedSurface(object):
    def __init__(self, r, d, atoms_num, layers, light_lambda, atom_row_max,
                 M, N, sigma, pl, Pt, atoms_area):
        self.r, self.d = r, d  # adjacent atom space, adjacent layer space
        self.atoms_num, self.light_lambda, self.layers, self.atoms_row_max = atoms_num, light_lambda, layers, atom_row_max
        self.M, self.N, self.sigma = M, N, sigma  # base antennas, users, noise var
        self.Pt = Pt  # transmit power

        self.atom_area = atoms_area  # for calculation the wave propogation
        self.w = self.get_weight_between_layers()
        self.phis = self.init_stack_ris_coef()
        self.beam = self.get_transmit_model_output(self.w, layers, self.phis)
        self.reset_env(pl)

    """
    stack metasurfaces part
    """

    def init_stack_ris_coef(self):
        phi = np.random.randn(self.atoms_num * self.layers) + 1j * np.random.randn(self.atoms_num * self.layers)
        phi = phi / np.abs(phi)
        phis = np.hstack((phi.real, phi.imag))
        return phis

    @staticmethod
    def get_ris_diag(phi):
        return np.diag(phi.reshape(-1))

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
            np.square((a[1] - (self.atoms_row_max + 1) / 2) * self.r - (b - (self.M + 1) / 2) * self.light_lambda / 2)
            + np.square((a[0] - (self.atoms_row_max + 1) / 2) * self.r)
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
            np.exp(1j * 2 * np.pi * r_l_mm / self.light_lambda) * self.atom_area
        return w

    def get_weight_between_layers(self):
        w = np.zeros((self.atoms_num, self.atoms_num), dtype='complex_')
        for i in range(self.atoms_num):
            for j in range(self.atoms_num):
                w[i, j] = self.get_w_between_atoms(self.get_index_of_atom(i), self.get_index_of_atom(j))
        return w

    def get_weight_first_layer(self):
        w = np.zeros((self.atoms_num, self.M), dtype='complex_')
        for i in range(self.atoms_num):
            for j in range(self.M):
                w[i, j] = self.get_w_first_layer(self.get_index_of_atom(i), j+1)
        return w

    def get_index_of_atom(self, n):
        return np.array([ceil((n + 1) / self.atoms_row_max), n % self.atoms_row_max + 1])

    def get_transmit_model_output(self, w, layers_num, phis):
        """
        get output of transmit stack surfaces
        :param w: weight between layers
        :param layers_num: numbers of layers
        :param phis: phis of all layers shape (-1, )
        :return: matrix of stack surfaces
        """
        output = np.identity(self.M)
        for i in range(layers_num):
            ris = self.get_ris_diag(
                phis[i * self.atoms_num: (i + 1) * self.atoms_num]
                + 1j * phis[layers_num * self.atoms_num + i * self.atoms_num: layers_num * self.atoms_num + (
                        i + 1) * self.atoms_num]
            )
            if i == 0:
                output = ris @ self.get_weight_first_layer() @ output
            else:
                output = ris @ w @ output
        return output

    """
    environment part
    """

    def initial_power(self):
        return [1 / self.M] * self.M

    def initial_action(self):
        # return self.init_stack_ris_coef()
        ris = self.init_stack_ris_coef()
        power_factor = self.initial_power()
        return np.hstack((ris, power_factor))

    def reset_env(self, pl, is_imperfect=False, uplink_pt=10, uplink_sigma=80):
        # Rayleigh channel
        G_ = (np.random.randn(self.N, self.atoms_num) + 1j * np.random.randn(self.N, self.atoms_num)) \
             / np.sqrt(2)
        # savemat(r'../data/temp_data/G_.mat', {'G_in': G_})
        # G_ = get_data_from_mat(r'../data/temp_data/G_.mat', 'G_in')
        G_ = np.diag(np.sqrt(pl)) @ G_
        self.G = self.get_hmiso_channel(G_)
        self.H = self.G @ self.beam
        if is_imperfect:
            imperfect_G_ = self.gen_imperfect_CSI(G_, uplink_pt=uplink_pt, uplink_sigma=uplink_sigma)
            self.imperfect_G = self.get_hmiso_channel(imperfect_G_)
            H = self.imperfect_G @ self.beam
        else:
            H = self.H
        a = self.initial_action()
        reward = self.get_reward(self.initial_power(), H)
        return self.get_state(a, reward)

    def get_hmiso_channel(self, G_):
        R_Tx = self.get_related_matrix(self.atoms_num)
        # R_Rx = self.get_r_channel(self.atoms_num)
        G = G_ @ sqrtm(R_Tx)
        return G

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

    def step(self, a, power, is_water_filling=True, is_imperfect=False):
        self.beam = self.get_transmit_model_output(self.w, self.layers, a)

        if is_water_filling:
            new_power, _ = iter_water_filling(self.G, self.beam, self.Pt, self.sigma, power)
            power = new_power / np.sum(new_power)
        if is_imperfect:
            self.imperfect_H = self.imperfect_G @ self.beam
            reward = self.get_reward(power, self.imperfect_H)
        else:
            self.H = self.G @ self.beam
            reward = self.get_reward(power, self.H)

        s_ = self.get_state(np.hstack((a, power)), reward)
        return s_, reward, power

    def get_state(self, a, r):
        a = a.reshape(-1)
        state = np.hstack((a, [r]))
        return state

    def get_reward(self, Pt_factor, H):
        r = 0
        p = self.Pt * np.abs(Pt_factor)

        for i in range(self.N):
            # signal = self.Pt * np.abs(Pt_factor[i]) * np.square(np.abs(self.G[i, :].T @ self.beam[:, i]))
            # noise = 0
            # for j in range(self.N):
            #     if j != i:
            #         noise += self.Pt * np.abs(Pt_factor[j]) * np.square(np.abs(self.G[i, :].T @ self.beam[:, j]))
            signal = p[i] * np.square(np.abs(H[i, i]))
            # noise = self.sigma
            # for j in range(self.N):
            #     if j != i:
            #         noise += self.Pt * np.abs(Pt_factor[j]) * np.square(np.abs(self.H[i, j]))
            noise = np.square(np.abs(H[i, :])).T @ p - np.square(np.abs(H[i, i])) * p[i] + self.sigma
            r += np.log2(1 + signal / noise)
        return r

    def gen_imperfect_CSI(self, H, uplink_pt, uplink_sigma):
        # error_matrx = np.random.normal(0, error_std, H.shape)
        error_matrx = 1 / np.sqrt(10 ** (uplink_pt / 10) / 1000) * (
                np.random.normal(0, uplink_sigma, H.shape) + 1j*np.random.normal(0, uplink_sigma, H.shape)) / np.sqrt(2)
        return H + error_matrx

    def get_G(self):
        return self.G

    def get_SIM(self):
        return self.beam
