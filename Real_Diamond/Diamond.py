import sys
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
sys.path.append(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'Main'))
from AGBAL import *
from tools import *
from color import *
from ARE import *
from DUAL import *
from DeepEn import *
import time
from copy import deepcopy
import arff
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
import datetime
warnings.filterwarnings('ignore')

def saveData(lossList, nameList, pathName):
    for name, loss in zip(nameList, lossList):
        np.save(f"{pathName }/{name}.npy", loss)

def splitTrainTestHold(df, test_n, train_n, hold_n, require, w=None):
    name = 'clarity'
    uni = np.unique(df[name])
    if w is None:
        w = np.ones(len(uni)) * 0.1
    nL = []
    for i in range(len(uni)):
        nL.append(w[i]*(df[name]==uni[i]).sum())
    nL = np.array(nL) / np.sum(nL) * (test_n + train_n)
    nL[2] = 0
    nL = np.astype(nL, np.int64)
    nL[2] = test_n + train_n - np.sum(nL)
    df1, df2 = pd.DataFrame(columns=df.columns), pd.DataFrame(columns=df.columns)
    for i, n in zip(range(len(uni)), nL):
        subdf = df[df[name] == uni[i]]
        ind = np.random.permutation(len(subdf))
        df1 = pd.concat([df1, subdf.iloc[ind[:n], :]], axis=0)
        df2 = pd.concat([df2, subdf.iloc[ind[n:], :]], axis=0)
    df1 = df1.iloc[np.random.permutation(len(df1)), :]
    df2 = df2.iloc[np.random.permutation(len(df2)), :]
    X, y = df1.drop(['price'], axis=1).values, df1['price'].values.reshape((-1,1))
    Xhold, yhold = df2.drop(['price'], axis=1).values[:hold_n], df2['price'].values.reshape((-1,1))[:hold_n]
    Xtest, ytest, X0, y0, Xrest, yrest = X[:test_n], y[:test_n], X[test_n:test_n+require], y[test_n:test_n+require], X[test_n+require:], y[test_n+require:]
    return Xtest, ytest, X0, y0, Xrest, yrest, Xhold, yhold

def auto_skew_transform(df, log, path, isLog, skew_threshold=1.0):
    skewed_features = []
    col_list = []
    skewness_list = []
    for col in df.columns:
        skewness = df[col].skew()
        if abs(skewness) > skew_threshold:
            skewed_features.append(col)
            df[col] = np.log1p(df[col])
            col_list.append(col)
            skewness_list.append(skewness)
    log(f"Applied log1p to "+', '.join([f"{col_list[i]} ({skewness_list[i]:.2f})" for i in range(len(col_list))]), path, islog=isLog)
    return df, skewed_features

def genLoss(n, repeatNum, K):
    lis = []
    for i in range(n):
        lis.append(np.zeros((repeatNum, K+1)))
    return lis

def logInfo(dic, Lpath):
    for k, v in dic.items():
        log(f"{k} : {v}", path=Lpath, islog=True)

# class wrapper:
#     def __init__(self, p):
#         self.p = p
#     def predict(self, X):
#         return self.p.predict(X).reshape((-1,1))
class wrapper:
    def __init__(self, pred1, pred2):
        self.pred1 = pred1
        self.pred2 = pred2
    def predict(self, X):
        return self.pred1.predict(X) - self.pred2.predict(X).reshape((-1,1))

if __name__ == '__main__':
    if os.path.split(os.getcwd())[1] != 'Real_Diamond':
        os.chdir(os.path.join(os.getcwd(), 'Real_Diamond'))
    setseed(0)
    with open('../Dataset/Diamond/dataset.arff', 'r') as f:
        data = arff.load(f)
    df = pd.DataFrame(data['data'], columns=[attr[0] for attr in data['attributes']])
    df.drop_duplicates(inplace=True)
    cut_mapping = {'Fair':0, 'Good':1, 'Very Good':2, 'Premium':3, 'Ideal':4}
    color_mapping = {x: i for x, i in zip(['D', 'E', 'F', 'G', 'H', 'I', 'J'], range(7))}
    clarity_mapping = {x: i for x, i in zip(['I1', 'SI2', 'SI1' , 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF'], range(8))}
    df['cut'] = df['cut'].map(cut_mapping)
    df['color'] = df['color'].map(color_mapping)
    df['clarity'] = df['clarity'].map(clarity_mapping)
    df['price'] = np.sqrt(df['price'])
    df = df.astype(float)
    d = df.shape[1] - 1

    """
    base = 0, 1 using methodList
        0 for AGBAL  1 for BMDAL
    base = 2, 3, 4  for 'CAL', 'GSxAL', 'DUAL'
    """
    K, require, ns1, ns2, base, method, seed, hold_n = 15, 200, 5, 15, 0, 2, 5, 1000
    if len(sys.argv) > 1:
        K, require, ns1, ns2, base, method, seed, hold_n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
        isLog = True
    else:
        isLog = False

    lrs = np.exp(np.linspace(np.log(1e-3), np.log(1e-4), K))
    methodList = ['lcmd', 'maxdiag', 'maxdet', 'fw', 'maxdist', 'bait', 'kmeanspp', 'random']
    nameList = ['AGBAL', 'BMDAL', 'DROP', 'ENSEM']
    name = f"{nameList[base]}_{methodList[method]}" if base <= 1 else nameList[base]

    Rdir = f"../Result/Real_Diamond/{K}_{require}_{ns1}-{ns2}_{seed}_{hold_n}"
    Ldir = f"../Log/Real_Diamond/{K}_{require}_{ns1}-{ns2}_{seed}_{hold_n}"
    Lpath = Ldir + f"/{name}.txt"
    checkDir("../Result")
    checkDir("../Result/Real_Diamond")
    checkDir(Rdir)
    checkDir("../Log")
    checkDir(f"../Log/Real_Diamond")
    checkDir(Ldir)

    w = [0.1,0.04,0.04,0.04,0.04,0.15,0.1,0.1]
    train_n, test_n, repeats = (3*K+1)*require, 2000, 20
    predHiddenDim = [ns1, ns2]
    if isLog:
        relog(Lpath)
        dic = {'K':K, 'd':d, 'train_n':train_n, 'test_n':test_n, 'require':require, 'repeats':repeats, 'predHiddenDim':predHiddenDim, 'seed':seed}
        logInfo(dic, Lpath)

    loss1 = genLoss(1, repeats, K)[0]
    loss2 = np.zeros(repeats)
    T = np.zeros((repeats, K))

    for rep in range(repeats):
        seed_rep = (rep + 1) * (np.abs(seed) + 1)
        tn = datetime.datetime.now().strftime('%H:%M:%S')
        log(f"#"*20+f" Repeat {rep+1} "+f"#"*20, path=Lpath, islog=isLog)
        log(f"Start at time {tn}", path=Lpath, islog=isLog)

        setseed(seed_rep)
        Xtest, ytest, X0, y0, restX, resty, Xhold, yhold = splitTrainTestHold(df, test_n, train_n, hold_n, require, w)
        agbal = AGBAL(d, predHiddenDim)
        agbal.pretrain(X0, y0, epochs=1000, lr=lrs[0])
        loss1[rep, 0] = np.mean((agbal.predictor.predict(Xtest) - ytest.reshape((-1,1))) ** 2)
        log_(f"{name}: {loss1[rep, 0]:.4f} ", Lpath, isLog)
        if base > 1:
            predictor = agbal.predictor
        setseed(seed_rep)
        if base == 0:
            for k in range(K):
                t1 = time.time()
                if (method == 0) and (k == 0):
                    requiredX, requiredy, restX, resty = agbal.selectNewFeaturesXY(restX, resty, require=require, selection_method=methodList[method], mute=True, naive=True)
                else:
                    are = ARE(agbal.X, agbal.Y, Xhold, yhold, 200, 0.1)
                    pred = RandomForestRegressor(n_estimators=200)
                    pred.fit(Xhold, yhold, are.ratio(Xhold, yhold))
                    wpred = wrapper(agbal.predictor, pred)
                    requiredX, requiredy, restX, resty = agbal.selectNewFeaturesXY(restX, resty, require=require, selection_method=methodList[method], mute=True, naive=False, pred=wpred)
                T[rep, k] = time.time() - t1
                _, _ = agbal.trainNext(requiredX, requiredy, mute=True, epochs=300, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((agbal.predictor.predict(Xtest) - ytest.reshape((-1,1))) ** 2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)
        elif base == 1:
            for k in range(K):
                t1 = time.time()
                requiredX, requiredy, restX, resty = agbal.selectNewFeaturesXY(restX, resty, require=require, selection_method=methodList[method], mute=True, naive=True)
                T[rep, k] = time.time() - t1
                _, _ = agbal.trainNext(requiredX, requiredy, mute=True, log=log, epochs=300, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((agbal.predictor.predict(Xtest) - ytest.reshape((-1,1)))**2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)
        elif base == 2:
            dual = DUAL(predictor, X0, y0, '2')
            for k in range(K):
                t1 = time.time()
                requiredX, requiredy, restX, resty = dual.selectNewFeaturesXY(restX, resty, require=require)
                T[rep, k] = time.time() - t1
                dual.trainNext(requiredX, requiredy, mute=True, log=log, epochs=300, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((dual.predictor.predict(Xtest) - ytest.reshape((-1, 1))) ** 2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)
        elif base == 3:
            deep = DeepEns(predictor, X0, y0, 5)
            for k in range(K):
                t1 = time.time()
                requiredX, requiredy, restX, resty = deep.selectNewFeaturesXY(restX, resty, require=require)
                T[rep, k] = time.time() - t1
                deep.trainNext(requiredX, requiredy, mute=True, log=log, epochs=300, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((deep.predictor.predict(Xtest) - ytest.reshape((-1, 1))) ** 2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)

        setseed(seed)
        agbal_ = AGBAL(d, predHiddenDim)
        agbal_.pretrain(Xhold, yhold, epochs=100, lr=lrs[0])
        _, _ = agbal_.trainNext(agbal.X, agbal.Y, mute=True, epochs=100, lr=lrs[-1])
        loss2[rep] = np.mean((agbal_.predictor.predict(Xtest) - ytest.reshape((-1,1))) ** 2)
        tn = datetime.datetime.now().strftime('%H:%M:%S')
        log(f"Auxiliary loss {loss2[rep]:.4f}", path=Lpath, islog=isLog)
        log(f"End at time {tn}", path=Lpath, islog=isLog)

    np.save(f"{Rdir}/Time_{name}.npy", T)
    saveData([loss1, loss2], [name, f"Aux_{name}"], Rdir)
    log("#" * 20 + f" All {repeats} Repeats Done " + "#" * 20, Lpath, isLog)
    log(f"Average Loss1 over {repeats} Repeats", Lpath, isLog)
    log(' '.join([f"{x:.4f}" for x in loss1.mean(0)]), Lpath, isLog)
    log(f"Average Loss2 over {repeats} Repeats: {np.mean(loss2):.4f}", Lpath, isLog)
    # for i in range(20):
    #     r = loss1[i:i+20].mean(0)
    #     r = (r.sum()-r[0]/2-r[-1]/2) / (r.shape[0]-1)
    #     log(f"AUC_{i}: {r:.4f}", Lpath, isLog)
    # r = loss1.mean(0)
    # r = (r.sum() - r[0] / 2 - r[-1] / 2) / (r.shape[0] - 1)
    # log(f"AUC: {r:.4f}", Lpath, isLog)