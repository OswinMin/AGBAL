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

if __name__ == '__main__':
    T = 15
    checkDir("../Figure/Add")
    methods = ['maxdiag', 'maxdet', 'bait', 'fw', 'maxdist', 'kmeanspp', 'lcmd']
    base = ['AGBAL', 'BMDAL']
    markers = ['d', 'p', '*', 'o', 'h', 4, 5, 6, 7, 'P', 'X', 's', '1']
    linestyle = [('solid', 'solid'), ('dotted', 'dotted'), ('dashdot', 'dashdot'), ]
    col = MyColor['dark'][1:len(methods)] + ['grey']
    fig, axes = plt.subplots(1, 2, figsize=(22, 6))
    for k in [0, 1]:
        for mind in range(len(methods)):
            m = methods[mind]
            for b in base[:1]:
                aucL = []
                for scale in [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]:
                    paths = f"../Result/TestP_{k}/200_15_20_{scale}/{b}_{m}.npy"
                    a = auc(np.load(paths).mean(0))
                    aucL.append(a)
                axes[k].plot(range(len(aucL)), aucL, label=f"{m}", marker=markers[mind], linestyle='solid', color=col[mind], linewidth=3.5, markersize=15)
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
    plt.subplots_adjust(top=0.83)
    plt.savefig("../Figure/Add/zeta.pdf", format='pdf')
    plt.show()
    raise KeyboardInterrupt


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

    paths = ['../Result/Real_Protein/15_200_5-15_5_1.0',
             '../Result/Real_Bike/15_200_25-30_5_2.0',
             '../Result/Real_Diamond/15_200_10-15_5',
             '../Result/Real_CT/15_200_20-20_128_50_0.1',
             '../Result/Real_Stock/15_200_20-10_5_0.4',]
    names = ['BIO', 'BIKE', 'DIAMOND', 'CT', 'STOCK']
    for kind in [0, 1, 2, 3, 4]:
        fig, axes = plt.subplots(2, 4, figsize=(22, 9))
        axes[-1, -1].remove()
        handles, labels = [], []
        for mind in range(len(methods)):
            m = methods[mind]
            b = base[0]
            aucL = []
            aucL_std = []
            for N in [100, 500, 1000, 10000]:
                path = f"{paths[kind]}_{N}/{b}_{m}.npy"
                a = auc(np.load(path).mean(0))
                aucL.append(a)
            path = f"{paths[kind]}_100/{base[1]}_{m}.npy"
            ab = auc(np.load(path).mean(0))
            axes[mind//4, mind%4].plot(range(len(aucL)), aucL, label=f"{m} ({b[:1]})", marker=markers[mind], linestyle='solid', color=col[mind], linewidth=3.5, markersize=15)
            axes[mind//4, mind%4].plot(range(len(aucL)), [ab]*len(aucL), label=f"{m} (B)", marker=markers[mind], linestyle='dashed', color=col[mind], linewidth=3.5, markersize=15)
            axes[mind//4, mind%4].set_xticks(range(4), [f"{x}" for x in [100, 500, 1000, 10000]])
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
        plt.savefig(f"../Figure/Add/naux_{names[kind]}.pdf", format='pdf')
        plt.show()


    with open("add.txt", "w") as f:
        for k in [0, 1]:
            rs = pd.DataFrame(index=base[::-1], columns=methods)
            for mind in range(len(methods)):
                m = methods[mind]
                for b in base:
                    paths = f"../Result/TestP_{k}/200_15_20_64.0/{b}_{m}.npy"
                    rs.loc[b, m] = auc(np.load(paths).mean(0))
            rs.index = ["BMDAL", "AGBAL (ours)"]
            rs.loc['Improvement', :] = 1 - rs.iloc[1,:] / rs.iloc[0,:]
            rs_str = rs.copy()
            for i in rs_str.index:
                for m in methods:
                    if i == "Improvement":
                        rs_str.loc[i, m] = f"${100*rs_str.loc[i, m]:.1f}\\%$"
                    else:
                        rs_str.loc[i, m] = f"${rs_str.loc[i, m]:.3f}$"

            f.write("#"*15+f" add {k+1} "+"#"*15+"\n")
            s = rs_str.to_latex(column_format='c'*(len(rs_str.columns)+1))
            f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
            f.write("#"*50+"\n\n\n")

        paths = ['../Result/Real_Protein/15_200_5-15_5_1.0',
                 '../Result/Real_Bike/15_200_25-30_5_2.0',
                 '../Result/Real_Diamond/15_200_10-15_5',
                 '../Result/Real_CT/15_200_20-20_128_50_0.1',
                 '../Result/Real_Stock/15_200_20-10_5_0.4', ]
        names = ['BIO', 'BIKE', 'DIAMOND', 'CT', 'STOCK']
        for kind in [0, 1, 2, 3, 4]:
            rs = pd.DataFrame(index=base[::-1], columns=methods)
            for mind in range(len(methods)):
                m = methods[mind]
                for b in base:
                    if b[0] == 'A':
                        path = f"{paths[kind]}_500/{b}_{m}.npy"
                    else:
                        path = f"{paths[kind]}_100/{b}_{m}.npy"
                    rs.loc[b, m] = auc(np.load(path).mean(0))
            rs.index = ["BMDAL", "AGBAL (ours)"]
            rs.loc['Improvement', :] = 1 - rs.iloc[1, :] / rs.iloc[0, :]
            rs_str = rs.copy()
            for i in rs_str.index:
                for m in methods:
                    if i == "Improvement":
                        rs_str.loc[i, m] = f"${100 * rs_str.loc[i, m]:.1f}\\%$"
                    else:
                        rs_str.loc[i, m] = f"${rs_str.loc[i, m]:.3f}$"
            f.write("#" * 15 + f" add {names[kind]} " + "#" * 15 + "\n")
            s = rs_str.to_latex(column_format='c' * (len(rs_str.columns) + 1))
            f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
            f.write("#" * 50 + "\n\n\n")