import os
import sys

parentdir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parentdir)
from old_code.utils import *
from matplotlib import pyplot as plt
from old_code.stack_surfaces_env import *
import time
from model_torch import *
from tqdm import tqdm
import numpy as np
from scipy.io import savemat

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# print("驱动为：", device)
# print("GPU型号： ", torch.cuda.get_device_name(0))
device = 'cpu'

def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_random_seed(1)

layers = 5
atoms_num = 49
atom_row_max = np.sqrt(atoms_num)
light_frequency = 28e9  # frequency of EM
light_lambda = 3e8 / light_frequency  # wavelength of EM
D_t = 5 * light_lambda
atoms_area = np.square(light_lambda) / 4
r = light_lambda / 2  # distance between atoms
d = D_t / layers  # distance between layers
M = N = 4
max_episodes = 1
sigma = 10 ** (-104 / 10) / 1000  # noise power -120 dbm
explore_init = 2
explore_decay_step = 200  # every explore_decay_step explore dacay one time
explore_decay = 0.95
Pt_dbm = 10  # transmit power (dBm)
Pt = 10 ** (Pt_dbm / 10) / 1000  # transmit power (W)
# sigma = 10 ** (-104 / 10)
# Pt = 10 ** (10/10) * 10 ** (5/10)
C_0 = -35  # unit: dB
d_r_high = 250  # unit: m
d_r_low = 100  # unit: m
high = 10  # unit: m
alpha = 3.5
pl = get_path_loss(M, d_r_low, d_r_high, high, C_0, alpha, D_t, light_lambda)
env = StackedSurface(r, d, atoms_num, layers, light_lambda, atom_row_max, M, N, sigma, pl, Pt, atoms_area)
s_dim = 2 * (layers * atoms_num) + 1 + M
a_dim = 2 * (layers * atoms_num) + M

lr_init = 4e-4
gamma = 0.99  # reward discount
tau = 0.01  # soft replacement
batch_size = 32

max_iter = 30000
memory_capacity = 5000
learning_threshold = batch_size * 200

random_action = random_action_init

drl_model = DDPGCNN
model_use = 'DDPGCNN'

critic_hidden_dim = (s_dim + a_dim) * 4
# critic_hidden_dim = 1000
reward_ddpg = np.zeros((max_episodes, max_iter - learning_threshold))
reward_random = np.zeros((max_episodes, max_iter - learning_threshold))
reward_ave_power = np.zeros((max_episodes, max_iter - learning_threshold))
random_reward_max = 0

agent_param = {
        's_dim': s_dim, 'a_dim': a_dim, 'atom_total': layers * atoms_num, 'power_dim': M,
        'lr_init': lr_init, 'memory_capacity': memory_capacity, 'batch_size': batch_size,
        'gamma': gamma, 'tau': tau, 'layers': layers, 'atoms_num': atoms_num, 'device': device,
        'critic_hidden_dim': critic_hidden_dim
    }

SIM_max = 0
p_max = 0
r_max = 0
# early stop judgement
max_reward_temp = 0
last_episodes = 0
for i in range(max_episodes):
    # begin of episode use different location of users and
    # reset model and noise
    pl = get_path_loss(M, d_r_low, d_r_high, high, C_0, alpha, D_t, light_lambda)
    s = env.reset_env(pl)
    m = drl_model(**agent_param)  # initial model
    t2 = time.time()
    var = explore_init  # noise
    power_random = 1 / M * np.ones(M)
    # power_drl = 1 / M * np.ones(M)
    pbar = tqdm(range(max_iter))  # show processing
    for j in pbar:
        a_drl = m.choose_action(s)

        a_drl[:-M] = whitening_and_norm(a_drl[:-M], var, layers, atoms_num, M)
        s_, r_drl, _ = env.step(a_drl[:-M], a_drl[-M:], False)

        if r_drl > r_max:
            sim_max = a_drl[:-M]
            temp = extract_phis_of_surfaces(a_drl[:-M], layers * atoms_num)
            SIM_max = temp.reshape(atoms_num, layers, order='F')
            p_max = a_drl[-M:]
            r_max = r_drl

        a_random = random_action(layers, atoms_num)
        _, r_random, power_random = env.step(a_random, power_random)
        # print('random: ', np.linalg.norm(a_drl), 'drl: ', np.linalg.norm(a_drl))
        _, r_ave_power, _ = env.step(a_drl, get_average_power(M), False)

        # judge if value is nan
        if np.isnan(np.hstack((s, a_drl, [r_drl], s_))).any():
            print('some values are nan and beak! ')
            break

        m.store_transition(s, a_drl, r_drl, s_)

        if m.pointer > learning_threshold:
            m.learn()
            # if m.pointer % 1000 == 0:
            #     for ii in range(10):
            #         _, _, power_drl = env.step(a_drl, power_drl)
            #         print(power_drl)
            reward_ddpg[i, j - learning_threshold] = r_drl
            reward_random[i, j - learning_threshold] = r_random
            if r_random > random_reward_max:
                random_reward_max = r_random
                random_reward_max_power = power_random
            reward_ave_power[i, j - learning_threshold] = r_ave_power
            # every step show information
            show = {'mean': reward_ddpg[i, :(j-learning_threshold)+1].mean(),
                    'max': reward_ddpg[i, :(j-learning_threshold)+1].max()}
            pbar.set_postfix(show)
            # explore exp decay
            var = explore_init * (explore_decay ** ((j - learning_threshold) / explore_decay_step))
        s = s_  # update state

        if r_drl > max_reward_temp:
            max_reward_temp = r_drl
            last_episodes = j
        judge_point = (m.pointer - memory_capacity) > 20000
        if (j == max_iter - 1) or (judge_point and (j - last_episodes > 1500)):
            t = time.time() - t2
            mean_reward = reward_ddpg[i].mean()
            max_reward = reward_ddpg[i].max()
            random_reward = reward_random[i].mean()
            print('Episode:', i,
                  'time: %.2f min,' % (t/60),
                  'mean: %.2f,' % mean_reward,
                  'max: %.2f,' % max_reward,
                  'random max: %.3f,' % random_reward_max)
            break

savemat(r'../data/temp_data/sim.mat', {'phase_transmit': SIM_max, 'p': p_max * Pt})

reward_drl_plot, average_drl = cal_average_reward(reward_ddpg)
reward_random_plot, average_random = cal_average_reward(reward_random, )
reward_ave_power_plot, _ = cal_average_reward(reward_ave_power)

random_max = np.zeros_like(reward_random)
for i in range(reward_random.shape[0]):
    for j in range(reward_random.shape[1]):
        if j == 0:
            temp = reward_random[i, j]
        else:
            temp = reward_random[i, :j].max()
        random_max[i, j] = temp
reward_random_max_plot, _ = cal_average_reward(random_max)

plt.plot(reward_drl_plot)
plt.plot(reward_random_max_plot)
plt.plot(average_random)
plt.plot(reward_ave_power_plot)
plt.xlabel('steps')
plt.ylabel('Sum rate')
plt.title(model_use + ' ' + env_use)
plt.legend(['DRL', 'max random', 'ave random', 'ave power'])

t = time.strftime('%m_%d_%H_%M', time.localtime(time.time()))
plt.savefig(r'../figure/' + model_use + '_' + str(lr_init) + '_' + env_use + '_' + t + '.png')
plt.show()
#
# data = pd.DataFrame(reward_ddpg)
# data.to_csv(r'../data/' + model_use + '_' + env_use + '_' + t + '.csv')

