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

def enh_df(df):
    df = df.copy()
    df['Avg Impro'] = np.zeros(len(df))
    enh = []
    for i in range(len(df)):
        if i % 2 == 0:
            df.loc[df.index[i], 'Avg Impro'] = (1 - df.iloc[i, :-1] / df.iloc[i+1, :-1]).mean()
            enh.append(df.loc[df.index[i], 'Avg Impro'])
    dfc = pd.DataFrame(np.zeros((0,df.shape[1])), columns=df.columns)
    dfc.loc['random', :] = df.loc['random (A)', :]
    ind = np.argsort(enh[:-1])
    col = [df.index[i][:-4] for i in range(0,len(df.index), 2)]
    for i in ind:
        dfc.loc[col[i], :] = df.loc[f"{col[i]} (B)", :]
        dfc.loc[f"{col[i]} (ours)", :] = df.loc[f"{col[i]} (A)", :]
    dfc_str = dfc.copy()
    for i in range(dfc.shape[1]-1):
        ind = np.argmin(dfc.iloc[:,i])
        for j in range(dfc.shape[0]):
            dfc_str.iloc[j, i] = f"${dfc.iloc[j, i]:.3f}$"
        dfc_str.iloc[ind, i] = f"$\\textbf{{{dfc.iloc[ind, i]:.3f}}}^*$"
    for i in range(dfc.shape[0]):
        if (i % 2 == 0) and (i > 0):
            dfc_str.iloc[i, -1] = f"${dfc.iloc[i, -1]*100:.1f}\\%$"
        else:
            dfc_str.iloc[i, -1] = ""
    return dfc, dfc_str

def reIndex(df, methods):
    dfc = pd.DataFrame(np.zeros((0,df.shape[1])), columns=df.columns)
    inlist = ['random']
    inlist_ = ['random']
    for m in methods[:-1]:
        inlist.append(m)
        inlist.append(f"{m} (ours)")
        inlist_.append(f"{m} (B)")
        inlist_.append(f"{m} (A)")
    for i in range(len(inlist)):
        dfc.loc[inlist[i], :] = df.loc[inlist_[i], :]
    return dfc


if __name__ == '__main__':
    T = 15
    paths = ['../Result/TestN_0/200_15_20',
             '../Result/TestN_1/200_15_20',
             '../Result/Real_Protein/15_200_5-15_5_1.0',
             '../Result/Real_Bike/15_200_25-30_5_2.0',
             '../Result/Real_Diamond/15_200_10-15_5',
             '../Result/Real_CT/15_200_20-20_128_50_0.1',
             '../Result/Real_Stock/15_200_20-10_5_0.4',
             ]
    cols = ["S1", "S2", "BIO", "BIKE", "DIAMOND", "CT", "STOCK"]
    methods = ['maxdiag', 'maxdet', 'bait', 'fw', 'maxdist', 'kmeanspp', 'lcmd', 'random']
    base = ['AGBAL', 'BMDAL']
    inds = []
    for m in methods:
        for b in base:
            inds.append(f"{m} ({b[:1]})")
    auxbase = [f'Aux_{x}' for x in base]
    
    auc_sum_df = pd.DataFrame(index=inds, columns=cols)
    auc_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    for pind in range(len(paths)):
        p = paths[pind]
        for m in methods:
            for b in base:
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
                if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
                    res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
                auc_sum_df.loc[f"{m} ({b[:1]})", cols[pind]] = np.round(summary_matrix(res), 4)
    # for i in range(auc_sum_df.shape[1]):
    #     ind = np.argmin(auc_sum_df.iloc[:,i])
    #     for j in range(auc_sum_df.shape[0]):
    #         auc_sum_df_str.iloc[j, i] = f"${auc_sum_df.iloc[j, i]:.3f}$"
    #     auc_sum_df_str.iloc[ind, i] = f"$\\textbf{{{auc_sum_df.iloc[ind, i]:.3f}}}^*$"
    # auc_sum_df_str.loc['random', :] = auc_sum_df_str.loc['random (A)', :]
    # auc_sum_df_str.drop(["random (A)", "random (B)"], inplace=True)
    _, auc_sum_df_str = enh_df(auc_sum_df)
    # raise KeyboardInterrupt

    mid_sum_df = pd.DataFrame(index=inds, columns=cols)
    mid_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    for pind in range(len(paths)):
        p = paths[pind]
        for m in methods:
            for b in base:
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
                if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
                    res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
                mid_sum_df.loc[f"{m} ({b[:1]})", cols[pind]] = np.round(res.mean(0)[10], 4)
    # for i in range(mid_sum_df.shape[1]):
    #     ind = np.argmin(mid_sum_df.iloc[:, i])
    #     for j in range(mid_sum_df.shape[0]):
    #         mid_sum_df_str.iloc[j, i] = f"${mid_sum_df.iloc[j, i]:.3f}$"
    #     mid_sum_df_str.iloc[ind, i] = f"$\\textbf{{{mid_sum_df.iloc[ind, i]:.3f}}}$"
    # mid_sum_df_str.loc['random', :] = mid_sum_df_str.loc['random (A)', :]
    # mid_sum_df_str.drop(["random (A)", "random (B)"], inplace=True)
    _, mid_sum_df_str = enh_df(mid_sum_df)

    with open("detail.txt", "w") as f:
        base = ['AGBAL', 'BMDAL']
        inds = []
        for m in methods:
            for b in base:
                inds.append(f"{m} ({b[:1]})")
        for pind in range(len(paths)):
            p = paths[pind]
            det_df = pd.DataFrame(index=inds, columns=range(T + 1))
            det_df_str = pd.DataFrame(index=inds, columns=range(T + 1), dtype='object')
            for m in methods:
                for b in base:
                    # name = f"{b}_{m}.npy"
                    # res = np.load(f"{p}/{name}")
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
                    det_df.loc[f"{m} ({b[:1]})", :] = np.round(res.mean(0), 4)
            for i in range(det_df.shape[1]):
                for j in range(mid_sum_df.shape[0]):
                    if (j % 2 == 0) and (j<det_df.shape[0]-1):
                        det_df_str.iloc[j, i] = f"$\\textbf{{{det_df.iloc[j, i]:.3f}}}$"
                    else:
                        det_df_str.iloc[j, i] = f"${det_df.iloc[j, i]:.3f}$"
            det_df_str.loc['random', :] = det_df_str.loc['random (B)', :]
            det_df_str.drop(["random (A)", "random (B)"], inplace=True)
            det_df_str = reIndex(det_df_str, methods)
            f.write("#" * 15 + f" {cols[pind]} " + "#" * 15 + "\n")
            s = det_df_str.to_latex(column_format='c' * (len(det_df_str.columns) + 2))
            f.write(re.sub(r"\n\\cline\{.*?\}", "", s))



    paths = ['../Result/TestP_0/200_15_20_8.0',
             '../Result/TestP_1/200_15_20_8.0',
             '../Result/Real_Protein/15_200_5-15_5_1.0',
             '../Result/Real_Bike/15_200_25-30_5_2.0',
             '../Result/Real_Diamond/15_200_10-15_5',
             '../Result/Real_CT/15_200_20-20_128_50_0.1',
             '../Result/Real_Stock/15_200_20-10_5_0.4',
             ]
    inds = []
    for m in methods:
        for b in ['', ' (Aux)']:
            inds.append(f"{m}{b}")
    fin_sum_df = pd.DataFrame(index=inds, columns=cols)
    fin_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    for pind in range(len(paths)):
        p = paths[pind]
        for m in methods:
            for b in [base[0], auxbase[0]]:
                # name = f"{b}_{m}.npy"
                # res = np.load(f"{p}/{name}")
                name = f"{b}_{m}.npy"
                if (pind > 1) and (b[:2] == 'AG'):
                    res = np.load(f"{p}_10000/{name}")
                elif (pind > 1) and (b[:2] == 'Au'):
                    res = np.load(f"{p}_10000/{name}")
                else:
                    res = np.load(f"{p}/{name}")
                if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
                    res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
                if b == "AGBAL":
                    res = res.mean(0)[-1]
                    b = ''
                else:
                    res = res.mean()
                    b = ' (Aux)'
                fin_sum_df.loc[f"{m}{b}", cols[pind]] = np.round(res, 4)
    for i in range(fin_sum_df.shape[1]):
        ind = np.argmin(fin_sum_df.iloc[:, i])
        for j in range(fin_sum_df.shape[0]):
            fin_sum_df_str.iloc[j, i] = f"${fin_sum_df.iloc[j, i]:.3f}$"

    with open("summary.txt", "w") as f:
        f.write("#"*15+" AUC "+"#"*15+"\n")
        s = auc_sum_df_str.to_latex(column_format='c'*(len(auc_sum_df_str.columns)+1))
        f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
        f.write("#"*50+"\n\n\n")
        f.write("#" * 15 + " 10 RMSE " + "#" * 15 + "\n")
        s = mid_sum_df_str.to_latex(column_format='c' * (len(mid_sum_df_str.columns) + 1))
        f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
        f.write("#" * 50 + "\n\n\n")
        f.write("#" * 15 + " AUX " + "#" * 15 + "\n")
        s = fin_sum_df_str.to_latex(column_format='c' * (len(fin_sum_df_str.columns) + 1))
        f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
        f.write("#" * 50 + "\n\n\n")

