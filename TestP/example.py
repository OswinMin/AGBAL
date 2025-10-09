import sys
import os
import matplotlib.pyplot as plt
import numpy as np
sys.path.append(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')), 'Main'))
from AGBAL import *
from tools import *
from color import *
from ARE import *
from copy import deepcopy
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
import warnings
import datetime
warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 20

class wrapper:
    def __init__(self, pred1, pred2):
        self.pred1 = pred1
        self.pred2 = pred2
    def predict(self, X):
        return self.pred1.predict(X) - self.pred2.predict(X).reshape((-1,1))

def label1(X):
    return (X.sum(-1)+np.random.normal(0, X.shape[1], X.shape[0])).reshape((-1,1))

def label2(X):
    return (2*X.sum(-1)+np.random.normal(0, X.shape[1], X.shape[0])).reshape((-1,1))

if __name__ == '__main__':
    d, lr = 10, 1e-2
    methodList = ['lcmd', 'maxdiag', 'maxdet', 'fw', 'maxdist', 'bait', 'kmeanspp']
    nameList = ['AGBAL', 'BMDAL']
    # name = f"{nameList[base]}_{methodList[method]}"
    n, require, hold_n, predHiddenDim = 200, 10, 1000, [20, 20]

    checkDir("../Figure")
    checkDir("../Figure/Example")

    setseed(0)
    X, restX, holdX = np.random.normal(0, 1, (n, d)), np.random.normal(0, 1, (n, d)), np.random.normal(0, 1, (hold_n, d))
    Y, restY, holdY = label1(X), label1(restX), label2(holdX)
    agbal = AGBAL(d, predHiddenDim)
    _, _ = agbal.pretrain(X, Y, epochs=500, lr=lr)
    phirest = (agbal.predictor.predict(restX) - restX.sum(-1).reshape((-1,1)))
    pca = PCA(n_components=2)
    pca.fit(restX)

    for method in range(len(methodList)):
        setseed(0)
        agbal_ = deepcopy(agbal)
        are = ARE(agbal_.X, agbal_.Y, holdX, holdY, 100, 0.1)
        pred = RandomForestRegressor(n_estimators=100)
        pred.fit(holdX, holdY, are.ratio(holdX, holdY))
        wpred = wrapper(agbal_.predictor, pred)
        restX_, restY_ = restX.copy(), restY.copy()
        requiredX1, requiredy1, _, _ = agbal_.selectNewFeaturesXY(restX_, restY_, require=require, selection_method=methodList[method], mute=True, naive=False, pred=wpred)
        phi1 = (agbal.predictor.predict(requiredX1) - requiredX1.sum(-1).reshape((-1,1)))

        setseed(0)
        agbal_ = deepcopy(agbal)
        restX_, restY_ = restX.copy(), restY.copy()
        requiredX2, requiredy2, _, _ = agbal_.selectNewFeaturesXY(restX_, restY_, require=require, selection_method=methodList[method], mute=True, naive=True)
        phi2 = (agbal_.predictor.predict(requiredX2) - requiredX2.sum(-1).reshape((-1, 1)))

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        s1 = axes[0].scatter(pca.transform(restX)[:,0], pca.transform(restX)[:,1], c=phirest.reshape(-1), cmap='coolwarm', alpha=0.9)
        axes[0].scatter(pca.transform(requiredX1)[:, 0], pca.transform(requiredX1)[:, 1], c=phi1.reshape(-1), cmap='coolwarm', marker='*', s=350)
        axes[0].scatter(pca.transform(requiredX1)[:, 0], pca.transform(requiredX1)[:, 1], edgecolors='black', marker='o', s=400, facecolors='none')
        axes[0].set_title(f'AGBAL-{methodList[method]}')
        axes[0].set_xlabel('PC-1')
        axes[0].set_ylabel('PC-2')
        s2 = axes[1].scatter(pca.transform(restX)[:,0], pca.transform(restX)[:,1], c=phirest.reshape(-1), cmap='coolwarm', alpha=0.9)
        axes[1].scatter(pca.transform(requiredX2)[:, 0], pca.transform(requiredX2)[:, 1], c=phi2.reshape(-1), cmap='coolwarm', alpha=0.9, marker='*', s=350)
        axes[1].scatter(pca.transform(requiredX2)[:, 0], pca.transform(requiredX2)[:, 1], edgecolors='black', marker='o', s=400, facecolors='none')
        axes[1].set_title(f'BMDAL-{methodList[method]}')
        axes[1].set_xlabel('PC-1')
        axes[1].set_ylabel('PC-2')
        cax = fig.add_axes([0.91,0.1,0.02,0.8])
        fig.colorbar(s1, cax=cax)
        fig.set_label("$\\phi_2(\\widehat{\\theta};x)$")
        plt.subplots_adjust(left=0.085, right=0.88, bottom=0.15, top=0.85)
        plt.savefig(f"../Figure/Example/{methodList[method]}.pdf", format='pdf')
        plt.show()
