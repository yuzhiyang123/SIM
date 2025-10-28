from old_code.utils import *
from matplotlib import pyplot as plt
import time
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 15

plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["mathtext.it"] = "Times New Roman:italic"
plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

data_path = r'../data/compare_scheme_Pt_sum_rate/'

mmse, param_mmse = get_data_from_file([r'../data/compare_mmse_Pt_sum_rate/mmse_result_09_05_15_M_4.csv'])

zf, param_zf = get_data_from_file([r'../data/compare_zf_Pt_sum_rate/zf_result_09_05_15_M_4.csv'])

param_a81, drl_a81, drl_ave_a81, random_max_a81, random_a81 = get_data_according_name(data_path, '_81')

# param_a49, drl_a49, drl_ave_a49, random_max_a49, random_a49 = get_data_according_name(data_path, '_49')

# param_a25, drl_a25, drl_ave_a25, random_max_a25, random_a25 = get_data_according_name(data_path, '_25')

ao = read_single_column_data_file(r'../data/AO/pt_81_ao.csv')

# cheak the param
if not param_mmse == param_zf == param_a81:
    raise Exception('param error')

fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
markersize = 8
ax.plot(param_a81, drl_a81, linestyle='-', marker='^', color='#C1C976', label='DRL', markersize=markersize)
ax.plot(param_a81, drl_ave_a81, linestyle='-', marker='>', color='#C8A9A1', label='DRL-UPA', markersize=markersize)
ax.plot(param_a81, random_a81, linestyle='-', marker='v', color='#77CCE0', label='Random', markersize=markersize)
ax.plot(param_a81, random_max_a81, linestyle='-', marker='<', color='#FEC2E4', label='Codebook', markersize=markersize)
ax.plot(param_a81, ao, linestyle='-.', marker='o', color='#4C87D6', label='AO', markersize=markersize)
ax.plot(param_a81, mmse, linestyle='--', marker='s', color='#FFD372', label='MMSE', markersize=markersize)
ax.plot(param_a81, zf, linestyle='--', marker='x', color='#F88078', label='ZF', markersize=markersize)


ax.set_xlabel("Transmit power $P$ (dBm)")
ax.set_ylabel('Average sum rate (bps/Hz)')
ax.set_ylim(-0.2, 12.5)

ax.grid(True, color='lightgray', linewidth=0.5)
plt.legend(loc='upper left', fontsize=14)

t = time.strftime('%m_%d_%H', time.localtime(time.time()))
fig_name = r'../figure/pt_multi_scheme' + '_' + t + '.png'
plt.savefig(fig_name)
plt.savefig('pt_multi_scheme.eps', format='eps')
plt.show()


