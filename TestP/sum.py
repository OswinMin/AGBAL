import sys
import os
import numpy as np
sys.path.append(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'Main'))
from tools import *
from color import *
from copy import deepcopy
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import warnings
import datetime
warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 20

def loaddata(path):
    loss1 = np.load(path+"/ENLCMD.npy")
    loss2 = np.load(path+"/LCMD.npy")
    return loss1, loss2

if __name__ == '__main__':
    n, K, d = 200, 15, 20
    nL = ['fw', 'lcmd', 'maxdet', 'maxdiag', 'maxdist']
    nameList = [f"BMDAL_{x}" for x in nL] + [f"GEMC_{x}" for x in nL]
    nameList_ = [f"BMDAL_{x}" for x in nL] + [f"AGBAL_{x}" for x in nL]

    checkDir("../Figure")
    checkDir("../Figure/Syn")
    markers = ['d', 'p', '*', 'o', 'h', 4, 5, 6, 7, 'P', 'X', 's', '1']
    linestyle = linestyle_tuple[1:6] + [('solid','solid')]*5
    col = MyColor['dark'][:5] + MyColor['dark']
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    for k in range(2):
        path0 = f"TestP_{k}/{n}_{K}_{d}"
        pL = [f"../Result/{path0}/{name}.npy" for name in nameList]
        rL = [np.load(path)[:20].mean(0).reshape((1, -1)) for path in pL]
        r = np.concatenate(rL, axis=0)
        for i in range(10):
            axes[k].plot(r[i, :], label=nameList_[i], marker=markers[i], linestyle=linestyle[i][1], color=col[i], linewidth=3, markersize=10)
        axes[k].set_xticks(range(0,r.shape[1],3))
        axes[k].set_xlabel('Epoch')
        axes[k].set_ylabel('MSE')
        axes[k].set_title(f"S.{k+1}")
    handles1, labels1 = axes[0].get_legend_handles_labels()
    handles1, labels1 = [handles1[i] for i in [0,5,1,6,2,7,3,8,4,9]], [labels1[i] for i in [0,5,1,6,2,7,3,8,4,9]]
    fig.legend(
        handles=handles1,
        labels=labels1,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=False,
        fontsize=20
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.84, bottom=0.1)
    plt.savefig("../Figure/Syn/MSE.pdf", format='pdf')
    plt.show()
