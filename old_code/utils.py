import csv

import numpy as np
# from tensorflow.python.client import device_lib
import os
from matplotlib import pyplot as plt
from scipy import io

def random_action_multimiso(N, M, K, Pt):
    phi = (np.random.randn(N) + 1j * np.random.randn(N)) / np.sqrt(2)
    G = (np.random.randn(M, K) + 1j * np.random.randn(M, K)) / np.sqrt(2)
    a = np.hstack((phi.real, phi.imag, G.reshape(-1).real, G.reshape(-1).imag))
    return norm_action_multimiso(a, N, M, K, Pt)


def random_action_siso(N, *args):
    phi = (np.random.randn(N) + 1j * np.random.randn(N)) / np.sqrt(2)
    phi_norm = np.abs(phi)
    phi = phi / phi_norm
    a = np.hstack((phi.real, phi.imag))
    return a


def random_action_stack_surfaces(layers, atoms):
    phi = np.random.randn(atoms * layers) + 1j * np.random.randn(atoms * layers)
    phi = phi / np.abs(phi)
    phis = np.hstack((phi.real, phi.imag))
    return phis


def random_action_stack_surfaces_with_power(layers, atoms, M):
    phi = np.random.randn(atoms * layers) + 1j * np.random.randn(atoms * layers)
    phi = phi / np.abs(phi)
    power = np.random.randn(M)
    power = power / np.sum(np.abs(power)) * np.sign(power)
    a = np.hstack((phi.real, phi.imag, power))
    return a


def random_action_init(layers, atoms):
    ris = np.exp(1j * np.random.randn(atoms * layers))
    return np.hstack((ris.real, ris.imag))


def random_action_stack_surfaces_with_water_filling_power(layers, atoms, P, G, SIM, sigma, p_last):
    phi = np.random.randn(atoms * layers) + 1j * np.random.randn(atoms * layers)
    phi = phi / np.abs(phi)
    power, _ = iter_water_filling(G, SIM, P, sigma, p_last)
    power = power / np.sum(power)
    a = np.hstack((phi.real, phi.imag))
    return a, power

def norm_action_multimiso(a, N, M, K, Pt):
    phi, g = extract_phi_and_g(a, N, M, K)
    
    phi = phi / np.abs(phi)
    g = g * np.sqrt(Pt / np.trace(g @ g.T.conj()))

    a = np.hstack((phi.real, phi.imag, g.reshape(-1).real, g.reshape(-1).imag))
    return a


def extract_phi_and_g(a, N, M, K):
    phi_real, phi_imag = a[:N], a[N:2 * N]
    g_real, g_imag = a[-2 * M * K:-M * K], a[-M * K:]
    
    phi = phi_real + 1j * phi_imag
    g = g_real + 1j * g_imag
    g = g.reshape(M, K)
    return phi, g


def cheak_norm(phi, g):
    p = np.abs(phi)
    pt = np.trace(g @ g.T.conj())
    return p, pt


def extract_and_cheak_phi_and_g(a, N, M, K):
    phi, g = extract_phi_and_g(a, N, M, K)
    p, pt = cheak_norm(phi, g)
    return p, pt


def extract_phis_of_surfaces(a, atom_total):
    phi = a[:atom_total] + 1j*a[atom_total:]
    return phi


def cal_average_reward(reward_array, axis=0, need_cum=True):
    """
    cal average reward array in different episodes and average reward line
    :param need_cum: is need cum sum average, bool
    :param axis: axis to cal the average, int
    :param reward_array: shape in (episodes, steps)
    :return: reward shape in (steps,) and average reward shape in (steps,)
    """
    reward = np.average(reward_array, axis)
    if need_cum:
        average_reward = reward.cumsum() / np.arange(1, reward_array.shape[1]+1)
    else:
        average_reward = 0
    return reward, average_reward


def cal_average_reward_by_index_list(reward_array, index_list, axis=0):
    for i in range(len(reward_array)):
        temp = np.average(reward_array[i][index_list[i], :], axis).reshape(1, -1)
        if i == 0:
            reward = temp
        else:
            reward = np.concatenate((reward, temp), axis=0)
    return reward


def get_all_gpus():
    local_device_protos = device_lib.list_local_devices()
    return [x.physical_device_desc for x in local_device_protos if x.device_type == 'GPU']


# def set_random_seed(seed=1):
#     os.environ['PYTHONHASHSEED'] = str(seed)
#     random.seed(seed)
#     np.random.seed(seed)
#     tf.set_random_seed(seed)
#     os.environ['TF_DETERMINISTIC_OPS'] = '1'
#     os.environ['TF_CUDNN_DETERMINISTIC'] = '1'


def get_path_loss(M, d_r_low, d_r_high, high, C_0, alpha, D_t, light_lambda):
    """
    generate path loss vector in different way
    :param M: the number of users
    :param d_r_low: min distance of distribution of users
    :param d_r_high: max distance of distribution of users
    :param high: the high of BS
    :param C_0:
    :param alpha:
    :param D_t: the thickness of SIM
    :param light_lambda: wave length of light
    :return: path loss vector
    """
    # test
    # a = np.array([100, 150, 125, 200])
    # user_d = np.sqrt(np.square(a) + np.square(high - D_t))
    # simulation 1
    user_d = np.sqrt(np.square(np.random.uniform(d_r_low, d_r_high, M)) + np.square(high - D_t))
    pl = 10 ** (C_0/10) * (user_d ** -alpha)
    # simulation 2
    # users = np.arange(1, M + 1)
    # location = 10 * users
    # user_d = np.sqrt(np.square(location) + np.square(location) + np.square(high - D_t))
    # pl = np.square(light_lambda/(4*np.pi)) / (user_d ** alpha)
    return pl


def get_action_average_power(a, M):
    a_temp = a[:-M]
    power = [1.0/M] * M
    return np.hstack((a_temp, power))


def get_average_power(M):
    return [1.0 / M] * M

def whitening_and_norm(a_drl, var, layers, atoms_num, M):
    """
    a function to whitening the action and norm action again
    :param a_drl: action itself
    :param var: variance of noise to add
    :param layers: layers of SIM
    :param atoms_num: atoms sum in a single metasurface
    :param M: data stream
    :return: action
    """
    a_drl = np.clip(np.random.normal(a_drl, var), -3, 3)
    a_drl = norm_ris_only(a_drl, layers * atoms_num)
    return a_drl


def norm_action_with_power(a_drl, ris_index, data_num):
    """
    norm action which is consist of ris and power factors
    :param a_drl: action itself
    :param ris_index: the index of ris
    :param data_num: number of data stream
    :return:
    """
    # ris_norm = np.sqrt(np.square(a_drl[:ris_index]) + np.square(a_drl[ris_index:-data_num]))
    power_factor = np.sum(np.abs(a_drl[-data_num:]))
    # power_norm = np.repeat(np.expand_dims(power_factor, 0), data_num, 0)
    # power_norm = power_norm * np.sign(a_drl[-data_num:])  # whitening may ture value of action to negative
    # a_drl = a_drl / np.hstack((ris_norm, ris_norm, power_norm))
    phase = np.angle(a_drl[:ris_index] + 1j * a_drl[ris_index:-data_num])
    new_a = np.exp(1j * phase)
    new_a = np.hstack((new_a.real, new_a.imag, np.abs(a_drl[-data_num:]) / power_factor))
    return new_a


def norm_action_add_power(a_drl, ris_index, G, SIM, P, sigma, p_last):
    """
    norm action which is consist of ris and power factors
    :param a_drl: action itself
    :param ris_index: the index of ris
    :param data_num: number of data stream
    :return:
    """
    phase = np.angle(a_drl[:ris_index] + 1j * a_drl[ris_index:])
    new_a = np.exp(1j * phase)
    p_new, _ = iter_water_filling(G, SIM, P, sigma, p_last)
    power = p_new / np.sum(p_new)
    new_a = np.hstack((new_a.real, new_a.imag))
    return new_a, power


def norm_ris_only(a_drl, ris_index):
    phase = np.angle(a_drl[:ris_index] + 1j * a_drl[ris_index:])
    new_a = np.exp(1j * phase)
    new_a = np.hstack((new_a.real, new_a.imag))
    return new_a

def cal_power_of_transmit_and_noise(Pt_dbm, snr=10):
    Pt = 10 ** (Pt_dbm / 10) / 1000  # transmit power (W)
    sigma = Pt / (10 ** (snr / 10))  # noise power
    return Pt, sigma


def get_non_nan_index_list(m_list_len, max_episodes):
    non_nan_index = []
    for i in range(m_list_len):
        non_nan_index.append(np.arange(0, max_episodes, 1))  # some episode have error value
    return non_nan_index


def update_non_nan_list(non_nan_index, index, i):
    return np.delete(non_nan_index[index], np.where(non_nan_index[index] == i))


def print_compelet():
    print(os.path.basename(__file__), 'complete')


def plot_simulation_figure_after_run(reward_ddpg, reward_ave_power, reward_random,
                                     reward_random_max, non_nan_index, param_list, name):
    reward_drl_plot = cal_average_reward_by_index_list(reward_ddpg, non_nan_index)
    reward_random_plot = cal_average_reward_by_index_list(reward_random, non_nan_index)
    reward_ave_power_plot = cal_average_reward_by_index_list(reward_ave_power, non_nan_index)
    reward_random_max_plot = cal_average_reward_by_index_list(reward_random_max, non_nan_index)
    for i in range(reward_drl_plot.shape[0]):
        plt.plot(reward_drl_plot[i])
        plt.plot(reward_ave_power_plot[i])
        plt.plot(reward_random_plot[i])
        plt.plot(reward_random_max_plot[i])
    plt.xlabel('steps')
    plt.ylabel('Sum rate')
    legend = []
    for i in range(reward_drl_plot.shape[0]):
        temp = str(param_list[i])
        legend.append('DRL' + temp)
        legend.append('DRL ave' + temp)
        legend.append('random' + temp)
        legend.append('random max' + temp)
    plt.legend(legend)
    plt.savefig(name)
    plt.show()


def plot_simulation_figure_without_random(reward_ddpg, reward_ave_power, non_nan_index, param_list, name):
    reward_drl_plot = cal_average_reward_by_index_list(reward_ddpg, non_nan_index)
    reward_ave_power_plot = cal_average_reward_by_index_list(reward_ave_power, non_nan_index)
    for i in range(reward_drl_plot.shape[0]):
        plt.plot(reward_drl_plot[i])
        plt.plot(reward_ave_power_plot[i])
    plt.xlabel('steps')
    plt.ylabel('Sum rate')
    legend = []
    for i in range(reward_drl_plot.shape[0]):
        temp = str(param_list[i])
        legend.append('DRL' + temp)
        legend.append('DRL ave' + temp)
    plt.legend(legend)
    plt.savefig(name)
    plt.show()


def plot_simulation_figure_by_list(reward_list, label_list, non_nan_index, param_list, name):
    reward_plot_list = []
    for i in reward_list:
        reward_plot_list.append(cal_average_reward_by_index_list(i, non_nan_index))
    for i in reward_plot_list:
        for j in range(i.shape[0]):
            plt.plot(i[j])
    plt.xlabel('steps')
    plt.ylabel('Sum rate')
    legend = []
    for i in range(reward_list[0].shape[0]):
        temp = str(param_list[i])
        for j in label_list:
            legend.append(j + temp)
    plt.legend(legend)
    plt.savefig(name)
    plt.show()


def get_max_array(reward_random):
    random_max = np.zeros_like(reward_random)
    for i in range(reward_random.shape[0]):
        for j in range(reward_random.shape[1]):
            for k in range(reward_random.shape[2]):
                if k == 0:
                    temp = reward_random[i, j, k]
                else:
                    temp = reward_random[i, j, :k].max()
                random_max[i, j, k] = temp
    return random_max


def cal_channel_user_to_user(G, SIM, i, j):
    return G[i, :] @ SIM[:, j]


def get_noise_to_channel_gain(G, SIM, P, p_last, sigma, users):
    channel_gain = np.zeros(users)
    for i in range(users):
        noise = sigma
        for j in range(users):
            if i != j:
                noise += np.square(np.abs(cal_channel_user_to_user(G, SIM, i, j))) * P * p_last[j]
        channel_gain[i] = noise / np.square(np.abs(cal_channel_user_to_user(G, SIM, i, i)))
    return channel_gain


def get_water_level_by_worst_channel(channel_sorted, N_remove, users):
    water_level = channel_sorted[users - N_remove - 1]
    powers = water_level - channel_sorted[np.arange(0, users - N_remove)]
    return water_level, powers


def iter_water_filling(G, SIM, P, sigma, p_last):
    """
    iter water filling and reture power allocation
    :param G: channel
    :param SIM: SIM matrix
    :param P: total power
    :param sigma: noise power
    :param p_last: the last power allocation
    :return: new power allocation
    """
    users = G.shape[0]
    # cal noise versus channel gain of channel of antenna i to user i
    channel_gain = get_noise_to_channel_gain(G, SIM, P, p_last, sigma, users)

    # sort the channel
    channel_sort_index = np.argsort(channel_gain)
    channel_sorted = channel_gain[channel_sort_index]

    # cal worst water level
    N_remove = 0  # the channel to remove
    water_level, powers = get_water_level_by_worst_channel(channel_sorted, N_remove, users)

    # when sum of power larger than total power, remove worst channel
    # until total power enough to allocation
    while (sum(powers) > P) and (N_remove < users):
        N_remove += 1
        water_level, powers = get_water_level_by_worst_channel(channel_sorted, N_remove, users)

    # allocate rest power to rest channel evenly
    power_rest = P - np.sum(powers)
    powers_temp = powers + power_rest / (users - N_remove)

    # resort the powers
    powers = np.zeros(users)
    powers[channel_sort_index[np.arange(0, users - N_remove)]] = powers_temp

    water_level = powers_temp[0] + channel_sorted[0]

    return powers, water_level


def get_file_name(dir_name):
    file_list = []
    for dirname, _, filenames in os.walk(dir_name):
        for filename in filenames:
            print(filename)
            file_list.append(filename)
    return file_list


def soft_update(net_target, net, tau):
    for target_param, param in zip(net_target.parameters(), net.parameters()):
        target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)


def hard_update(net_target, net):
    for target_param, param in zip(net_target.parameters(), net.parameters()):
        target_param.data.copy_(param.data)


def write_data_to_file(file_path, mode, data):
    """
    wirte data to file and close the file
    to save the data
    :param file_path: str
    :param mode: 'w' or 'a'
    :param data: data to write, list
    :return:
    """
    with open(file_path, mode=mode, newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(data)


def cal_means_of_lists(l):
    return np.array([sum(sublist) / len(sublist) for sublist in l])


def get_data_from_file(file_path):
    """
    get data from data file to 2D array
    :param file_path: list
    :return:
    """
    # initial set data structure
    data = {}
    for f in file_path:
        with open(f, newline='') as csvfile:
            reader = csv.reader(csvfile)

            # skip header
            next(reader)

            for row in reader:
                simulation, result = float(row[0]), float(row[1])
                if simulation in data:
                    data[simulation].append(result)
                else:
                    data[simulation] = [result]
    data_list = [results for _, results in sorted(data.items())]
    # transform set to list
    return cal_means_of_lists(data_list), sorted(data.keys())


def get_data_from_mat(file_path, var_name):
    d = io.loadmat(file_path)
    return d[var_name]


def get_data_according_name(dic_path, str_remain):
    """
    according the name to load the data form files
    :param dic_path: str, root dic
    :param str_remain: str, the last str in file name
    :return:drl data, drl_ave data, random data and random_max data
    """
    file_list = os.listdir(dic_path)
    file_end_str = str_remain + '.csv'
    file_s_list = [s for s in file_list if file_end_str in s]
    drl_data, param = get_data_from_file([dic_path + i for i in file_s_list if 'drl_result_' in i])
    drl_ave_data, _ = get_data_from_file([dic_path + i for i in file_s_list if 'drl_ave_result_' in i])
    random_max_data, _ = get_data_from_file([dic_path + i for i in file_s_list if 'random_max_result_' in i])
    random_data, _ = get_data_from_file([dic_path + i for i in file_s_list if 'random_result_' in i])
    return param, drl_data, drl_ave_data, random_max_data, random_data


def get_npy_data_according_name(dic_path, str_time):
    reward_ddpg = np.load(dic_path + 'reward_drl_' + str_time + '.npy')
    reward_ave_power = np.load(dic_path + 'reward_average_power_' + str_time + '.npy')
    reward_random = np.load(dic_path + 'reward_random_' + str_time + '.npy')
    reward_random_max = np.load(dic_path + 'reward_random_max_' + str_time + '.npy')
    return reward_ddpg, reward_ave_power, reward_random, reward_random_max


def cal_smooth_data(data, axis=1):
    smooth_reward = data.cumsum(axis) / np.arange(1, data.shape[-1] + 1)
    return smooth_reward


def get_sum_rate(H, N, pt, sigma):
    r = 0
    for i in range(N):
        signal = pt[i] * np.square(np.abs(H[i, i]))
        noise = np.square(np.abs(H[i, :])).T @ pt - np.square(np.abs(H[i, i])) * pt[i] + sigma
        r += np.log2(1 + signal / noise)
    return r


def gen_pl_channel(M, pl):
    H = (np.random.randn(M, M) + 1j * np.random.randn(M, M)) / np.sqrt(2)
    H = np.diag(np.sqrt(pl)) @ H
    return H


def read_single_column_data_file(f_name):
    with open(f_name, newline='') as csvfile:
        reader = csv.reader(csvfile)
        ao = []
        for row in reader:
            result = float(row[0])
            ao.append(result)
    return ao


def waterfilling(Channels, TotalPower, NoisePower):

    Channels_SortIndexes = np.argsort(Channels)[::-1]
    Channels_Sorted = Channels[Channels_SortIndexes]

    N_Channels = Channels.size 
    N_RemovedChannels = 0  

    WaterLevel = NoisePower / (Channels_Sorted[N_Channels - N_RemovedChannels - 1])
    Powers = WaterLevel - (NoisePower / Channels_Sorted[np.arange(0, N_Channels - N_RemovedChannels)])

    while (sum(Powers) > TotalPower) and (N_RemovedChannels < N_Channels):
        N_RemovedChannels += 1
        WaterLevel = NoisePower / (Channels_Sorted[N_Channels - N_RemovedChannels - 1])
        Powers = WaterLevel - (NoisePower / Channels_Sorted[np.arange(0, N_Channels - N_RemovedChannels)])

    Power_Remine = TotalPower - np.sum(Powers)
    Powers_Opt_Temp = Powers + Power_Remine / (N_Channels - N_RemovedChannels)

    Powers_Opt = np.zeros([N_Channels])
    Powers_Opt[Channels_SortIndexes[np.arange(0, N_Channels - N_RemovedChannels)]] = Powers_Opt_Temp

    # WaterLevel = Powers_Opt_Temp[0] + NoisePower / Channels_Sorted[0]

    return Powers_Opt


