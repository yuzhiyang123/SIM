from old_code.utils import *
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
import time
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 15

plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Times New Roman"
plt.rcParams["mathtext.it"] = "Times New Roman:italic"
plt.rcParams["mathtext.bf"] = "Times New Roman:bold"

data_path = r'../data/compare_scheme_layers_sum_rate/'

param_p0, drl_p0, drl_ave_p0, random_max_p0, random_p0 = get_data_according_name(data_path, '_0')

param_p10, drl_p10, drl_ave_p10, random_max_p10, random_p10 = get_data_according_name(data_path, '_10')

ao_p10 = read_single_column_data_file(r'../data/AO/layer_81_ao_pt_10.csv')
ao_p0 = read_single_column_data_file(r'../data/AO/layer_81_ao_pt_0.csv')

show_range = [0,1,2,3,4]
# cheak the param
if not param_p0 == param_p10:
    raise Exception('param error')

param_p0 = np.array(param_p0)[show_range]
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)

ax.plot(param_p0, drl_p10[show_range], linestyle='-', marker='o', color='#FB8857')
ax.plot(param_p0, drl_p0[show_range], linestyle='-.', marker='o', color='#FB8857')

ax.plot(param_p0, random_p10[show_range], linestyle='-', marker='x', color='#80D172')
ax.plot(param_p0, random_p0[show_range], linestyle='-.', marker='x', color='#80D172')

ax.plot(param_p0, random_max_p10[show_range], linestyle='-', marker='^', color='#A788EB')
ax.plot(param_p0, random_max_p0[show_range], linestyle='-.', marker='^', color='#A788EB')

ax.plot(param_p0, drl_ave_p10[show_range], linestyle='-', marker='s', color='#64B6EA')
ax.plot(param_p0, drl_ave_p0[show_range], linestyle='-.', marker='s', color='#64B6EA')

ax.plot(param_p0, np.array(ao_p10)[show_range], linestyle='-', marker='*', color='#C8A9A1', markersize=10)
ax.plot(param_p0, np.array(ao_p0)[show_range], linestyle='-.', marker='*', color='#C8A9A1', markersize=10)

ax.plot(param_p0, np.ones_like(drl_p0[show_range]) * -2, linestyle='-', marker='o' , color='#FB8857', label=r'DRL')
ax.plot(param_p0, np.ones_like(drl_p0[show_range]) * -2, linestyle='-', marker='*', color='#C8A9A1', markersize=10, label=r'AO')
ax.plot(param_p0, np.ones_like(drl_p0[show_range]) * -2, linestyle='-', marker='^', color='#A788EB', label=r'Codebook')
ax.plot(param_p0, np.ones_like(drl_p0[show_range]) * -2, linestyle='-', marker='s', color='#64B6EA', label=r'DRL-UPA')
ax.plot(param_p0, np.ones_like(drl_p0[show_range]) * -2, linestyle='-', marker='x', color='#80D172', label=r'Random')

ax.set_xlabel("The number of layers of the SIM, $L$")
ax.set_ylabel('Average sum rate (bps/Hz)')
ax.set_ylim(-0.2, 7)
# p10
arrow_props = dict(arrowstyle='->', linewidth=0.7, color='black')
ax.annotate(r'$P=10$ dBm', xy=(1.5, 4), xytext=(2.1, 3.4), arrowprops=arrow_props, fontsize=12)

ellipse = Ellipse((1.3, 3.8), width=0.3, height=1.3, angle=0, edgecolor='black', facecolor='none', linestyle='dashed')
ax.add_patch(ellipse)

ax.annotate('', xy=(1.5, 2.9), xytext=(2.1, 3.4), arrowprops=arrow_props)
ax.annotate('', xy=(1.5, 1.4), xytext=(2.2, 3.4), arrowprops=arrow_props)
ax.annotate('', xy=(2.2, 0.51), xytext=(2.3, 3.4), arrowprops=arrow_props)
# ax.annotate('', xy=(2.5, 4.5), xytext=(2.4, 3.7), arrowprops=arrow_props)

# p0
arrow_props = dict(arrowstyle='->', linewidth=0.7, color='black')
ax.annotate(r'$P=0$ dBm', xy=(3.5, 3.5), xytext=(4, 4), arrowprops=arrow_props, fontsize=12)

ellipse = Ellipse((4.3, 1.45), width=0.3, height=1.5, angle=0, edgecolor='black', facecolor='none', linestyle='dashed')
ax.add_patch(ellipse)

# ax.annotate('', xy=(4.1, 2.08), xytext=(4.2, 3.9), arrowprops=arrow_props)
# ax.annotate('', xy=(4.2, 1.3), xytext=(4.3, 3.9), arrowprops=arrow_props)
ax.annotate('', xy=(4.3, 2.1), xytext=(4.4, 3.9), arrowprops=arrow_props)
ax.annotate('', xy=(4.7, 0.2), xytext=(4.5, 3.9), arrowprops=arrow_props)


# ax.text(0.2, 0.7, 'Text', fontsize=9, ha='center', va='center')
ax.grid(True, color='lightgray', linewidth=0.5)
plt.legend(bbox_to_anchor=(0.29, 0.76), fontsize=12)

t = time.strftime('%m_%d_%H', time.localtime(time.time()))
fig_name = r'../figure/layers_sum_rate' + '_' + t + '.png'
plt.savefig(fig_name)
plt.savefig('layers_sum_rate.eps', format='eps')
plt.show()


