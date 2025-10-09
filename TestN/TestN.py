import sys
import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
sys.path.append(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'Main'))
from AGBAL import *
from tools import *
from color import *
from ARE import *
from copy import deepcopy
from sklearn.ensemble import RandomForestRegressor
import warnings
import datetime
warnings.filterwarnings('ignore')

def saveData(lossList, nameList, pathName):
    for name, loss in zip(nameList, lossList):
        np.save(f"../Result/{pathName}/{name}.npy", loss)

def genLoss(n, repeatNum, K):
    lis = []
    for i in range(n):
        lis.append(np.zeros((repeatNum, K+1)))
    return lis

def logOneLoss(name, loss, log, Lpath, isLog):
    log(f"{name} : "+', '.join([f"{x:.4f}" for x in loss]), Lpath, isLog)

class wrapper:
    def __init__(self, pred1, pred2):
        self.pred1 = pred1
        self.pred2 = pred2
    def predict(self, X):
        return self.pred1.predict(X) - self.pred2.predict(X).reshape((-1,1))

if __name__ == '__main__':
    if os.path.split(os.getcwd())[1] != 'TestN':
        os.chdir(os.path.join(os.getcwd(), 'TestN'))
    n, K, d, mean, auxN, base, method = 200, 15, 20, 1, 2000, 0, 1
    if len(sys.argv) > 1:
        n, K, d, mean, auxN, base, method = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])  # 预训练样本量 # 一次更新样本量 # 更新次数 # 数据维数
        isLog = True
    else:
        isLog = False
    """
    nn = 0
    base = 0, 1 using methodList
    base = 2, 3, 4
    """
    lrs = np.exp(np.linspace(np.log(1e-4), np.log(1e-6), K))
    lrs[0] = 1e-2
    methodList = ['lcmd', 'maxdiag', 'maxdet', 'fw', 'maxdist', 'bait', 'kmeanspp', 'random']
    nameList = ['AGBAL', 'BMDAL']
    name = f"{nameList[base]}_{methodList[method]}"
    Lpath = f"../Log/TestN_{mean}/{n}_{K}_{d}_{auxN}/{name}.txt"
    repeatNum, require, hold_n, predHiddenDim = 20, n, auxN, [50,50]

    checkDir("../Log")
    checkDir(f"../Log/TestN_{mean}")
    checkDir(f"../Log/TestN_{mean}/{n}_{K}_{d}_{auxN}")
    checkDir("../Result")
    checkDir(f"../Result/TestN_{mean}")
    checkDir(f"../Result/TestN_{mean}/{n}_{K}_{d}_{auxN}")

    if isLog:
        relog(Lpath)
        infoDic = {'n':n, 'K':K, 'd':d, 'auxN':auxN, 'mean':mean, 'base':base, 'method':method, 'name':name, 'predHiddenDim':predHiddenDim}
        for key, val in infoDic.items():
            log(f"{key} : {val}", Lpath, isLog)

    if mean == 0:
        def oraMean(X: np.ndarray):
            Y = np.abs(np.log(np.abs(X)+1)).sum(-1).reshape((-1, 1))
            return Y
    else:
        def oraMean(X: np.ndarray):
            Y = (np.abs(X)**0.5).sum(-1).reshape((-1, 1))
            return Y
    def deltaX(X: np.ndarray):
        return np.cos(np.abs(X).sum(-1)).reshape((-1, 1))
    def oracleLabel(s, X: np.ndarray):
        Y = oraMean(X) + np.random.normal(0, 1, (X.shape[0], 1)) * (np.abs(oraMean(X))) ** 0.5 + deltaX(X) * s
        Y = Y.reshape((-1, 1)) / 4
        return Y
    def genXY(loc, scale, n, d, s):
        X = np.random.normal(loc, scale, size=(n, d))
        Y = oracleLabel(s, X)
        return X, Y

    setseed(0)
    testX, testY = genXY(0, 1, 2000, d, 0)
    loss1 = genLoss(1, repeatNum, K)[0]
    loss2 = np.zeros(repeatNum)
    phi_restX = np.zeros((repeatNum, 3*K*n))
    phi_requiredX = np.zeros((repeatNum, require))
    for rep in range(repeatNum):
        tn = datetime.datetime.now().strftime('%H:%M:%S')
        log("#" * 20 + f" Repeat {rep} Start at {tn} " + "#" * 20, Lpath, isLog)
        seed_rep = (rep+1) * 5
        setseed(seed_rep)
        X, Y = genXY(0, 1, n, d, 0)
        restX, restY = genXY(0, 1, 3*K*n, d, 0)
        agbal = AGBAL(d, predHiddenDim)
        _, _ = agbal.pretrain(X, Y, epochs=2000, lr=lrs[0])
        loss1[rep, 0] = np.mean((agbal.predictor.predict(testX) - testY.reshape((-1,1))) ** 2)
        log_(f"{name}: {loss1[rep, 0]:.4f} ", Lpath, isLog)
        phi_restX[rep, :] = (agbal.predictor.predict(restX) - oraMean(restX)).reshape(-1)

        setseed(seed_rep)
        holdX, holdY = genXY(0, 1, hold_n, d, 16)

        setseed(seed_rep)
        if base == 0:
            for k in range(K):
                are = ARE(agbal.X, agbal.Y, holdX, holdY, 100, 0.1)
                pred = RandomForestRegressor(n_estimators=100)
                pred.fit(holdX, holdY, are.ratio(holdX, holdY))
                wpred = wrapper(agbal.predictor, pred)
                requiredX, requiredy, restX, restY = agbal.selectNewFeaturesXY(restX, restY, require=require, selection_method=methodList[method], mute=True, naive=False, pred=wpred)
                if k == 0:
                    phi_requiredX[rep, :] = (agbal.predictor.predict(requiredX) - oraMean(requiredX)).reshape(-1)
                _, _ = agbal.trainNext(requiredX, requiredy, mute=True, epochs=200, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((agbal.predictor.predict(testX) - testY.reshape((-1,1))) ** 2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)
        elif base == 1:
            for k in range(K):
                requiredX, requiredy, restX, restY = agbal.selectNewFeaturesXY(restX, restY, require=require, selection_method=methodList[method], mute=True, naive=True)
                if k == 0:
                    phi_requiredX[rep, :] = (agbal.predictor.predict(requiredX) - oraMean(requiredX)).reshape(-1)
                _, _ = agbal.trainNext(requiredX, requiredy, mute=True, log=log, epochs=200, lr=lrs[k])
                loss1[rep, k + 1] = np.mean((agbal.predictor.predict(testX) - testY.reshape((-1,1))) ** 2)
                log_(f"{loss1[rep, k + 1]:.4f} ", Lpath, isLog)
            log_("\n", Lpath, isLog)

        setseed(seed_rep)
        agbal_ = AGBAL(d, predHiddenDim)
        agbal_.pretrain(holdX, holdY, epochs=100, lr=lrs[0])
        _, _ = agbal_.trainNext(agbal.X, agbal.Y, mute=True, epochs=100, lr=lrs[-1])
        loss2[rep] = np.mean((agbal_.predictor.predict(testX) - testY.reshape((-1,1))) ** 2)
        log(f"Auxiliary loss {loss2[rep]:.4f}", path=Lpath, islog=isLog)
        tn = datetime.datetime.now().strftime('%H:%M:%S')
        log("#"*20+f" Repeat {rep} Done at {tn} "+"#"*20, Lpath, isLog)

    log("#"*20+f" All {repeatNum} Repeats Done "+"#"*20, Lpath, isLog)
    log(f"Average Loss over {repeatNum} Repeats", Lpath, isLog)
    log(' '.join([f"{x:.4f}" for x in loss1.mean(0)]), Lpath, isLog)
    saveData([loss1, loss2, phi_restX, phi_requiredX], [name, f"Aux_{name}", 'phi_tt', f'phi_{name}'], f"TestN_{mean}/{n}_{K}_{d}_{auxN}")
