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
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import warnings
import datetime
warnings.filterwarnings('ignore')

def saveData(lossList, nameList, pathName):
    for name, loss in zip(nameList, lossList):
        np.save(f"{pathName }/{name}.npy", loss)

def splitTrainTestHold(X, y, ind, test_n, train_n, hold_n, require):
    Xhold, yhold = X[~ind], y[~ind]
    per = np.random.permutation(len(Xhold))
    Xhold, yhold = Xhold[per[:hold_n]], yhold[per[:hold_n]]
    X_, y_ = X[ind], y[ind]
    per = np.random.permutation(len(X_))
    X_, y_ = X_[per][:test_n+train_n], y_[per][:test_n+train_n]
    Xtest, ytest, X0, y0, Xrest, yrest = X_[:test_n], y_[:test_n], X_[test_n:test_n+require], y_[test_n:test_n+require], X_[test_n+require:], y_[test_n+require:]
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

def selectDF(X, y, d):
    X_ = np.zeros((X.shape[0], d))
    c = []
    for i in range(d):
        corr = []
        for j in range(X.shape[1]):
            corr.append(np.abs(np.corrcoef(X[:, j], y)[0, 1]))
        corr = np.array(corr)
        inds = np.argsort(corr)[-1]
        X_[:, i], X = X[:, inds], np.delete(X, inds, 1)
        c.append(np.corrcoef(X_[:, i], y)[0, 1])
        model = LinearRegression()
        model.fit(X_[:, [i]], y)
        y = y - model.predict(X_[:, [i]])
    return X_, c

def dealInd(ind):
    # True: target False: auxiliary
    v, c = np.unique(ind, return_counts=True)
    per = np.random.permutation(len(c))
    v, c = v[per], c[per]
    cusum = np.cumsum(c)
    v = v[:np.where(cusum>20000)[0][1]]
    mask = np.zeros_like(ind, dtype=bool)
    for a in v:
        mask[ind==a] = True
    return ~mask

class wrapper:
    def __init__(self, pred1, pred2):
        self.pred1 = pred1
        self.pred2 = pred2
    def predict(self, X):
        return self.pred1.predict(X) - self.pred2.predict(X).reshape((-1,1))

def noiseLabel(y, meany, stdy, ratio=0.2):
    n = y.shape[0]
    cor_n = int(n * ratio)
    mask = np.zeros((n, 1), dtype=bool)
    mask[np.random.choice(n, cor_n, replace=False)] = 1
    y[mask] = np.random.normal(meany, stdy, size=cor_n)
    return y

if __name__ == '__main__':
    if os.path.split(os.getcwd())[1] != 'Real_CT':
        os.chdir(os.path.join(os.getcwd(), 'Real_CT'))
    """
    base = 0, 1 using methodList
        0 for AGBAL  1 for BMDAL
    base = 2, 3, 4  for 'CAL', 'GSxAL', 'DUAL'
    """

    K, require, ns1, ns2, base, method, seed, d, ratio, hold_n = 15, 200, 20, 20, 0, 3, 725, 50, 0.2, 1000
    if len(sys.argv) > 1:
        K, require, ns1, ns2, base, method, seed, d, ratio, hold_n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), float(sys.argv[9]), int(sys.argv[10])
        isLog = True
    else:
        isLog = False
    lrs = np.exp(np.linspace(np.log(1e-2), np.log(1e-4), K))
    methodList = ['lcmd', 'maxdiag', 'maxdet', 'fw', 'maxdist', 'bait', 'kmeanspp', 'random']
    nameList = ['AGBAL', 'BMDAL', 'DROP', 'ENSEM']
    name = f"{nameList[base]}_{methodList[method]}" if base <= 1 else nameList[base]
    Rdir = f"../Result/Real_CT/{K}_{require}_{ns1}-{ns2}_{seed}_{d}_{ratio}_{hold_n}"
    Ldir = f"../Log/Real_CT/{K}_{require}_{ns1}-{ns2}_{seed}_{d}_{ratio}_{hold_n}"
    Lpath = Ldir + f"/{name}.txt"
    checkDir("../Result")
    checkDir("../Result/Real_CT")
    checkDir(Rdir)
    checkDir("../Log")
    checkDir(f"../Log/Real_CT")
    checkDir(Ldir)

    setseed(seed)
    df = pd.read_csv("../Dataset/CT/CT.csv")
    df.drop_duplicates(inplace=True)
    ind_, df = df.loc[:, 'patientId'], df.iloc[:, 1:]
    unil = []
    for i in range(df.shape[1]):
        unil.append(len(np.unique(df.iloc[:, i])))
    unil = np.array(unil)
    df, unil = df.iloc[:, unil>1], unil[unil>1]
    X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values**0.5
    X, corr = selectDF(X, y, d)
    y = y.reshape((-1,1))
    meany, stdy = np.mean(y), np.std(y)

    train_n, test_n, repeats = (3*K+1)*require, 2000, 20
    ind = dealInd(ind_)
    predHiddenDim = [ns1, ns2]
    if isLog:
        relog(Lpath)
        dic = {'K':K, 'd':d, 'train_n':train_n, 'test_n':test_n, 'hold_n':hold_n, 'require':require, 'repeats':repeats, 'predHiddenDim':predHiddenDim, 'seed':seed, 'ratio':ratio}
        logInfo(dic, Lpath)
    log(f"Total {d} features, with gradual correlation " + " ".join([f"{x:.3f}" for x in corr]), path=Lpath, islog=isLog)
    log(f"Target pool {(ind).sum()} samples.", path=Lpath, islog=isLog)
    log(f"Auxiliary pool {(~ind).sum()} samples.", path=Lpath, islog=isLog)

    loss1 = genLoss(1, repeats, K)[0]
    loss2 = np.zeros(repeats)
    T = np.zeros((repeats, K))

    for rep in range(repeats):
        seed_rep = (rep + 1) * (np.abs(seed) + 1)
        tn = datetime.datetime.now().strftime('%H:%M:%S')
        log(f"#"*20+f" Repeat {rep+1} "+f"#"*20, path=Lpath, islog=isLog)
        log(f"Start at time {tn}", path=Lpath, islog=isLog)

        setseed(seed_rep)
        Xtest, ytest, X0, y0, restX, resty, Xhold, yhold = splitTrainTestHold(X, y, ind, test_n, train_n, hold_n, require)
        yhold = noiseLabel(yhold, meany, stdy, ratio)
        setseed(seed_rep)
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
                if (k == 0) and (method==0):
                    requiredX, requiredy, restX, resty = agbal.selectNewFeaturesXY(restX, resty, require=require, selection_method=methodList[method], mute=True, naive=True)
                else:
                    are = ARE(agbal.X, agbal.Y, Xhold, yhold, 100, 0.1)
                    pred = RandomForestRegressor(n_estimators=100)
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
        _, _ = agbal_.trainNext(agbal.X, agbal.Y, mute=True, epochs=100, lr=lrs[0])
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