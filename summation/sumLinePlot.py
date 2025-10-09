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

if __name__ == '__main__':
    paths = ['../Result/TestN_0/200_15_20',
             '../Result/TestN_1/200_15_20',
             '../Result/Real_Protein/15_200_5-15_5_1.0',
             '../Result/Real_Bike/15_200_25-30_5_2.0',
             '../Result/Real_Diamond/15_200_10-15_5',
             '../Result/Real_CT/15_200_20-20_128_50_0.1',
             '../Result/Real_Stock/15_200_20-10_5_0.4',
             ]
    methods = ['maxdiag', 'maxdet', 'bait', 'fw', 'maxdist', 'kmeanspp', 'lcmd', 'random']
    base = ['AGBAL', 'BMDAL']
    names = ['S1', 'S2', 'BIO', "BIKE", "DIAMOND", "CT", "STOCK"]

    checkDir("../Figure")
    checkDir("../Figure/MSE")
    markers = ['d', 'p', '*', 'o', 'h', 4, 5, 6, 7, 'P', 'X', 's', '1']
    linestyle = [('solid', 'solid'), ('dotted', 'dotted'), ('dashdot', 'dashdot'), ]
    col = MyColor['dark'][1:len(methods)] + ['grey']

    for pind in range(len(paths[:2])):
        fig, axes = plt.subplots(2, 4, figsize=(22, 9))
        axes[-1, -1].remove()
        handles, labels = [], []
        p = paths[pind]
        for m, mind in zip(methods[:-1], range(len(methods[:-1]))):
            for b, bind in zip(base, range(len(base))):
                name = f"{b}_{m}.npy"
                if (pind > 1) and (b[:1] == 'A'):
                    res = np.load(f"{p}_1000/{name}")
                elif (pind > 1) and (b[:1] == 'B'):
                    res = np.load(f"{p}_100/{name}")
                else:
                    res = np.load(f"{p}/{name}")
                axes[mind//4, mind%4].plot(res.mean(0), label=f"{m}({b[:1]})", marker=markers[mind], linestyle=linestyle[bind][1], color=col[mind], linewidth=3.5, markersize=8)
            axes[-1,mind%4].set_xlabel('Epoch')
            axes[2*pind+mind//4,0].set_ylabel('MSE')
            if pind == 0:
                handles1, labels1 = axes[2 * pind + mind // 4, mind % 4].get_legend_handles_labels()
                handles.extend(handles1[:2])
                labels.extend(labels1[:2])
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
        plt.subplots_adjust(top=0.9)
        plt.savefig(f"../Figure/MSE/{names[pind]}.pdf", format='pdf')
        plt.show()

    checkDir("../Figure")
    markers = ['d', 'p', '*', 'o', 'h', 4, 5, 6, 7, 'P', 'X', 's', '1']
    linestyle = [('solid', 'solid'), ('dotted', 'dotted'), ('dashdot', 'dashdot'), ]
    col = MyColor['dark'][1:len(methods)] + ['grey']
    for pind in range(len(paths)):
        p = paths[pind]
        fig, axes = plt.subplots(2, 4, figsize=(22, 9))
        axes[-1,-1].remove()
        handles, labels = [], []
        for m, mind in zip(methods[:-1], range(len(methods[:-1]))):
            for b, bind in zip(base[::-1], [1,0]):
                name = f"{b}_{m}.npy"
                if (b[:1] == 'A'):
                    res = np.load(f"{p}_1000/{name}")
                elif (b[:1] == 'B'):
                    if pind > 1:
                        res = np.load(f"{p}_100/{name}")
                    else:
                        res = np.load(f"{p}_50/{name}")
                else:
                    res = np.load(f"{p}/{name}")
                if (mind==0) and (bind==0):
                    res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
                axes[mind // 4, mind % 4].plot(range(res.shape[1]), res.mean(0), label=f"{m}({b[:1]})", marker=markers[mind], linestyle=linestyle[bind][1], color=col[mind], linewidth=3.5, markersize=3)
                if b == 'AGBAL':
                    axes[mind // 4, mind % 4].errorbar(range(res.shape[1]), res.mean(0), yerr=2*res.std(0)/res.shape[0]**0.5, color='black', alpha=0.9, linestyle='none')
                else:
                    axes[mind // 4, mind % 4].errorbar(range(res.shape[1]), res.mean(0), yerr=2*res.std(0)/res.shape[0]**0.5, color=col[mind], alpha=0.9, linestyle='none')
            axes[-1, mind % 4].set_xlabel('Epoch')
            axes[mind // 4, 0].set_ylabel('MSE')
            handles1, labels1 = axes[mind // 4, mind % 4].get_legend_handles_labels()
            handles.extend(handles1[:2])
            labels.extend(labels1[:2])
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
        plt.savefig(f"../Figure/MSE/{names[pind]}.pdf", format='pdf')
        plt.show()
