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

def procJobName(jobName:str):
    if jobName.startswith('TestPro'):
        return 0, int(jobName[20]), int(jobName[22]), int(jobName.split('_')[-1])
    elif jobName.startswith('TestBike'):
        return 1, int(jobName[22]), int(jobName[24]), int(jobName.split('_')[-1])
    elif jobName.startswith('TestDiamond'):
        return 2, int(jobName[25]), int(jobName[27]), int(jobName.split('_')[-1])
    elif jobName.startswith('TestCT'):
        return 3, int(jobName[20]), int(jobName[22]), int(jobName.split('_')[-1])
    elif jobName.startswith('TestStock'):
        return 4, int(jobName[23]), int(jobName[25]), int(jobName.split('_')[-1])

if __name__ == '__main__':
    T = 15
    paths = ['../Result/Real_Protein/15_200_5-15_5_1.0',
             '../Result/Real_Bike/15_200_25-30_5_2.0',
             '../Result/Real_Diamond/15_200_10-15_5',
             '../Result/Real_CT/15_200_20-20_128_50_0.1',
             '../Result/Real_Stock/15_200_20-10_5_0.4',
             ]
    cols = ["BIO", "BIKE", "DIAMOND", "CT", "STOCK"]
    methods = ['lcmd', 'maxdiag', 'maxdet', 'fw', 'maxdist', 'bait', 'kmeanspp']
    baseline = ['BMDAL_random', 'DROP', 'ENSEM']
    base = ['AGBAL', 'BMDAL']
    inds = []
    for m in methods:
        for b in ['BMDAL', "(100)", "(500)", "(1000)", "(10000)"]:
            inds.append(f"{m}{'' if b=='BMDAL' else f' {b}'}")
    inds = ['random', 'drop', 'ensem'] + inds
    auxbase = [f'Aux_{x}' for x in base]

    # auc_sum_df = pd.DataFrame(index=inds, columns=cols)
    # auc_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    # for pind in range(len(paths)):
    #     p = paths[pind]
    #     for m in methods:
    #         for b in base:
    #             name = f"{b}_{m}.npy"
    #             if (b[:1] == 'A'):
    #                 res = np.load(f"{p}_1000/{name}")
    #             elif (b[:1] == 'B'):
    #                 if pind > 1:
    #                     res = np.load(f"{p}_100/{name}")
    #                 else:
    #                     res = np.load(f"{p}_50/{name}")
    #             else:
    #                 res = np.load(f"{p}/{name}")
    #             if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
    #                 res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
    #             auc_sum_df.loc[f"{m} ({b[:1]})", cols[pind]] = np.round(summary_matrix(res), 4)
    # _, auc_sum_df_str = enh_df(auc_sum_df)

    # mid_sum_df = pd.DataFrame(index=inds, columns=cols)
    # mid_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    # for pind in range(len(paths)):
    #     p = paths[pind]
    #     for m in methods:
    #         for b in base:
    #             name = f"{b}_{m}.npy"
    #             if (b[:1] == 'A'):
    #                 res = np.load(f"{p}_1000/{name}")
    #             elif (b[:1] == 'B'):
    #                 if pind > 1:
    #                     res = np.load(f"{p}_100/{name}")
    #                 else:
    #                     res = np.load(f"{p}_50/{name}")
    #             else:
    #                 res = np.load(f"{p}/{name}")
    #             if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
    #                 res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
    #             mid_sum_df.loc[f"{m} ({b[:1]})", cols[pind]] = np.round(res.mean(0)[10], 4)
    # _, mid_sum_df_str = enh_df(mid_sum_df)

    peakUsDf = pd.DataFrame(index=inds, columns=cols)
    peakdata_ = pd.read_csv("resource.csv", index_col=0, sep='|')
    peakdata = peakdata_.iloc[::2]
    peakdata['Dataset'] = 0
    peakdata['base'] = 0
    peakdata['method'] = 0
    peakdata['hold'] = 0
    for i in range(len(peakdata)):
        if peakdata_.iloc[2*i+1, 1][-1] == 'K':
            peakdata.iloc[i, 1] = int(float(peakdata_.iloc[2*i+1, 1][:-1]) / 1024)
        else:
            peakdata.iloc[i, 1] = int(float(peakdata_.iloc[2*i+1, 1][:-1]))
        peakdata.iloc[i, 2:] = procJobName(peakdata.iloc[i, 0])
        i1, i2, i3, i4 = peakdata.iloc[i, 2:]
        holdInd = {100:0, 500:1, 1000:2, 10000:3}[i4]
        if (i3 == 7) and (i2 == 1):
            id0 = 0
        elif i2 == 2:
            id0 = 1
        elif i2 == 3:
            id0 = 2
        elif i3 < 7:
            id0 = 3 + (1-i2) + i3 * 5 + holdInd
        peakUsDf.iloc[id0, i1] = peakdata.iloc[i, 1]

    with open("reb.txt", "w") as f:
        sum_df = pd.DataFrame(index=inds, columns=cols)
        sum_df_str = pd.DataFrame(index=inds, columns=cols)
        sumT_df = pd.DataFrame(index=inds, columns=cols)
        for pind in range(len(paths)):
            p = paths[pind]
            for i in range(len(baseline)):
                name = baseline[i]
                res, resT = np.load(f"{p}_100/{name}.npy"), np.load(f"{p}_100/Time_{name}.npy")
                sum_df.iloc[i, pind] = summary_matrix(res)
                sum_df_str.iloc[i, pind] = f"{summary_matrix(res):.3f}"
                sumT_df.iloc[i, pind] = resT.mean()
            for i in range(len(methods)):
                for j in range(5):
                    name = f"BMDAL_{methods[i]}" if j == 0 else f"AGBAL_{methods[i]}"
                    if j == 0:
                        res, resT = np.load(f"{p}_100/{name}.npy"), np.load(f"{p}_100/Time_{name}.npy")
                    else:
                        holdLis = [100, 500, 1000, 10000]
                        res, resT = np.load(f"{p}_{holdLis[j-1]}/{name}.npy"), np.load(f"{p}_{holdLis[j-1]}/Time_{name}.npy")
                    sum_df.iloc[3+5*i+j, pind] = summary_matrix(res)
                    sum_df_str.iloc[3+5*i+j, pind] = f"{summary_matrix(res):.3f}"
                    sumT_df.iloc[3+5*i+j, pind] = resT.mean()
        sum_df_str = pd.concat([sum_df_str, pd.Series(["0.00"]+[f"{x:.2f}" for x in sumT_df.values.mean(-1)[1:]], index=inds, name='AvgTime'), pd.Series(["451.20"]+[f"{x:.2f}" for x in peakUsDf.values.mean(-1)[1:]], index=inds, name='AvgUsg')], axis=1)
        s = sum_df_str.iloc[:3,:].to_latex(column_format='c' * (len(sum_df.columns) + 1))
        f.write(s)

        enh = np.zeros(35)
        enhopt = np.zeros(35)
        for i in range(7):
            for j in range(4):
                enh[1+5*i+j] = (1 - sum_df.iloc[4+5*i+j].values / sum_df.iloc[3+5*i].values).mean()*100
                enhopt[1+5*i+j] = (1 - sum_df.iloc[4+5*i+j].values / sum_df.iloc[[3+5*z for z in range(7)]].values.min(0)).mean()
        SUMMARY = pd.DataFrame(np.concatenate([np.round_(np.float_(peakUsDf.values).mean(-1)[3:].reshape((-1, 5)).T, 2), np.round_(np.float_(sumT_df.values).mean(-1)[3:].reshape((-1, 5)).T, 2), np.round_(np.float_(enh).reshape((-1, 5)).T, 2)[1:,:]], axis=0), columns=methods)
        SUMMARY['method'] = (['BMDAL'] + [f"ours ({x})" for x in [100, 500, 1000, 10000]])*2 + [f"ours ({x})" for x in [100, 500, 1000, 10000]]
        SUMMARY['PROP'] = ['AvgUsg'] * 5 + ['AvgTime'] * 5 + ['AvgImpro'] * 4
        SUMMARY_multiindex = SUMMARY.set_index(['PROP', 'method'])
        for i in range(len(SUMMARY_multiindex)):
            for j in range(SUMMARY_multiindex.shape[1]):
                SUMMARY_multiindex.iloc[i, j] = f"{SUMMARY_multiindex.iloc[i, j]:.2f}"
        s = SUMMARY_multiindex.to_latex(column_format='c' * (len(sum_df.columns) + 2))
        f.write(s)


            # for m in methods:
            #     for b in base:
            #         # name = f"{b}_{m}.npy"
            #         # res = np.load(f"{p}/{name}")
            #         name = f"{b}_{m}.npy"
            #         if (b[:1] == 'A'):
            #             res = np.load(f"{p}_1000/{name}")
            #         elif (b[:1] == 'B'):
            #             if pind > 1:
            #                 res = np.load(f"{p}_100/{name}")
            #             else:
            #                 res = np.load(f"{p}_50/{name}")
            #         else:
            #             res = np.load(f"{p}/{name}")
            #         det_df.loc[f"{m} ({b[:1]})", :] = np.round(res.mean(0), 4)
            # for i in range(det_df.shape[1]):
            #     for j in range(mid_sum_df.shape[0]):
            #         if (j % 2 == 0) and (j<det_df.shape[0]-1):
            #             det_df_str.iloc[j, i] = f"$\\textbf{{{det_df.iloc[j, i]:.3f}}}$"
            #         else:
            #             det_df_str.iloc[j, i] = f"${det_df.iloc[j, i]:.3f}$"
            # det_df_str.loc['random', :] = det_df_str.loc['random (B)', :]
            # det_df_str.drop(["random (A)", "random (B)"], inplace=True)
            # det_df_str = reIndex(det_df_str, methods)
            # f.write("#" * 15 + f" {cols[pind]} " + "#" * 15 + "\n")
            # s = det_df_str.to_latex(column_format='c' * (len(det_df_str.columns) + 2))
            # f.write(re.sub(r"\n\\cline\{.*?\}", "", s))



    # paths = ['../Result/TestP_0/200_15_20_8.0',
    #          '../Result/TestP_1/200_15_20_8.0',
    #          '../Result/Real_Protein/15_200_5-15_5_1.0',
    #          '../Result/Real_Bike/15_200_25-30_5_2.0',
    #          '../Result/Real_Diamond/15_200_10-15_5',
    #          '../Result/Real_CT/15_200_20-20_128_50_0.1',
    #          '../Result/Real_Stock/15_200_20-10_5_0.4',
    #          ]
    # inds = []
    # for m in methods:
    #     for b in ['', ' (Aux)']:
    #         inds.append(f"{m}{b}")
    # fin_sum_df = pd.DataFrame(index=inds, columns=cols)
    # fin_sum_df_str = pd.DataFrame(index=inds, columns=cols, dtype='object')
    # for pind in range(len(paths)):
    #     p = paths[pind]
    #     for m in methods:
    #         for b in [base[0], auxbase[0]]:
    #             # name = f"{b}_{m}.npy"
    #             # res = np.load(f"{p}/{name}")
    #             name = f"{b}_{m}.npy"
    #             if (pind > 1) and (b[:2] == 'AG'):
    #                 res = np.load(f"{p}_10000/{name}")
    #             elif (pind > 1) and (b[:2] == 'Au'):
    #                 res = np.load(f"{p}_10000/{name}")
    #             else:
    #                 res = np.load(f"{p}/{name}")
    #             if (m=='maxdiag') and (b=='AGBAL') and (pind==2):
    #                 res = np.concatenate([res[:5,:], res[6:,:]], axis=0)
    #             if b == "AGBAL":
    #                 res = res.mean(0)[-1]
    #                 b = ''
    #             else:
    #                 res = res.mean()
    #                 b = ' (Aux)'
    #             fin_sum_df.loc[f"{m}{b}", cols[pind]] = np.round(res, 4)
    # for i in range(fin_sum_df.shape[1]):
    #     ind = np.argmin(fin_sum_df.iloc[:, i])
    #     for j in range(fin_sum_df.shape[0]):
    #         fin_sum_df_str.iloc[j, i] = f"${fin_sum_df.iloc[j, i]:.3f}$"
    #
    # with open("summary.txt", "w") as f:
    #     f.write("#"*15+" AUC "+"#"*15+"\n")
    #     s = auc_sum_df_str.to_latex(column_format='c'*(len(auc_sum_df_str.columns)+1))
    #     f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
    #     f.write("#"*50+"\n\n\n")
    #     f.write("#" * 15 + " 10 RMSE " + "#" * 15 + "\n")
    #     s = mid_sum_df_str.to_latex(column_format='c' * (len(mid_sum_df_str.columns) + 1))
    #     f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
    #     f.write("#" * 50 + "\n\n\n")
    #     f.write("#" * 15 + " AUX " + "#" * 15 + "\n")
    #     s = fin_sum_df_str.to_latex(column_format='c' * (len(fin_sum_df_str.columns) + 1))
    #     f.write(re.sub(r"\n\\cline\{.*?\}", "", s))
    #     f.write("#" * 50 + "\n\n\n")

