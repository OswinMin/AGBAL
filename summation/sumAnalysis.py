import sys
import os
import numpy as np
sys.path.append(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'Main'))
from tools import *
from color import *
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import warnings
import datetime
import re
warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 20

def auc(arr):
    return (arr.sum()-arr[0]/2-arr[-1]/2) / (len(arr)-1)

def summary_matrix(res):
    return auc(res.mean(0))

def calRank(d, dtt):
    d = np.abs(d)
    dtt = np.abs(dtt)
    r = []
    for i in range(d.shape[0]):
        meanrank = (d[i,:].reshape((-1,1)) > dtt[i,:].reshape((1,-1))).mean()
        r.append(meanrank)
    return r

if __name__ == '__main__':
    T = 15
    checkDir("../Figure/Add")
    methods = ['maxdiag', 'maxdet', 'bait', 'fw', 'maxdist', 'kmeanspp', 'lcmd']
    base = ['AGBAL', 'BMDAL']
    markers = ['d', 'p', '*', 'o', 'h', 4, 5, 6, 7, 'P', 'X', 's', '1']
    linestyle = [('solid', 'solid'), ('dotted', 'dotted'), ('dashdot', 'dashdot'), ]
    col = MyColor['dark'][1:len(methods)] + ['grey']
    for k in [0, 1]:
        fig, axes = plt.subplots(2, 4, figsize=(22, 9))
        axes[-1, -1].remove()
        handles, labels = [], []
        for mind in range(len(methods)):
            m = methods[mind]
            b = base[0]
            rL = []
            rL_std = []
            for auxN in [50,100,300,500,1000]:
                paths = f"../Result/TestN_{k}/200_15_20_{auxN}/phi_{b}_{m}.npy"
                pathstt = f"../Result/TestN_{k}/200_15_20_{auxN}/phi_tt.npy"
                data = np.load(paths)
                data_tt = np.load(pathstt)
                r = calRank(data, data_tt)
                # r = np.abs(data).mean()
                rL.append(np.mean(r))
                rL_std.append(np.std(np.abs(data).mean(-1))/np.sqrt(data.shape[0]))
                # print(np.mean(np.abs(data_tt)))
            paths = f"../Result/TestN_{k}/200_15_20_50/phi_{base[1]}_{m}.npy"
            pathstt = f"../Result/TestN_{k}/200_15_20_50/phi_tt.npy"
            data = np.load(paths)
            data_tt = np.load(pathstt)
            r = calRank(data, data_tt)
            print(np.mean(r), rL[-1])
            axes[mind//4, mind%4].plot(range(len(aucL)), aucL, label=f"{m}", marker=markers[mind], linestyle='solid', color=col[mind], linewidth=3.5, markersize=15)
                # axes[k].errorbar(range(len(aucL)), aucL, yerr=np.std(aucL)/np.sqrt(len(aucL)), color=col[mind], linestyle='none')
        axes[k].set_xticks(range(6), [f"{2**x}" for x in range(1,7)])
        axes[k].set_xlabel("$\\zeta$")
        axes[k].set_ylabel("AUC")
        axes[k].set_title(f"S{k+1}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=7,
        frameon=False,
        fontsize=20
    )
    plt.tight_layout(pad=1)
    plt.subplots_adjust(top=0.85)
    plt.savefig("../Figure/Add/zeta.pdf", format='pdf')
    plt.show()


    for k in [0, 1]:
        fig, axes = plt.subplots(2, 4, figsize=(22, 9))
        axes[-1, -1].remove()
        handles, labels = [], []
        for mind in range(len(methods)):
            m = methods[mind]
            b = base[0]
            aucL = []
            aucL_std = []
            for N in [50, 100, 300, 500, 1000]:
                paths = f"../Result/TestN_{k}/200_15_20_{N}/{b}_{m}.npy"
                a = auc(np.load(paths).mean(0))
                aucL.append(a)
            paths = f"../Result/TestN_{k}/200_15_20_50/{base[1]}_{m}.npy"
            ab = auc(np.load(paths).mean(0))
            axes[mind//4, mind%4].plot(range(len(aucL)), aucL, label=f"{m} ({b[:1]})", marker=markers[mind], linestyle='solid', color=col[mind], linewidth=3.5, markersize=15)
            axes[mind//4, mind%4].plot(range(len(aucL)), [ab]*len(aucL), label=f"{m} (B)", marker=markers[mind], linestyle='dashed', color=col[mind], linewidth=3.5, markersize=15)
            axes[mind//4, mind%4].set_xticks(range(5), [f"{x}" for x in [50, 100, 300, 500, 1000]])
            axes[-1, mind % 4].set_xlabel('$N_{\\rm aux}$')
            axes[mind // 4, 0].set_ylabel('AUC')
            handles1, labels1 = axes[mind // 4, mind % 4].get_legend_handles_labels()
            handles.extend(handles1[:2])
            labels.extend(labels1[:2])
        # axes[k].set_title(f"S{k + 1}")
        # handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(
            handles=handles,
            labels=labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=7,
            frameon=False,
            fontsize=20
        )
        plt.tight_layout(pad=1)
        plt.subplots_adjust(top=0.85)
        plt.savefig(f"../Figure/Add/naux{k+1}.pdf", format='pdf')
        plt.show()