import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bmdal_reg'))

import numpy as np
import torch
from tools import *
from Predictor import *
from copy import deepcopy
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from bmdal_reg.bmdal.feature_data import TensorFeatureData
from bmdal_reg.bmdal.algorithms import select_batch, BatchSelectorImpl

class AGBAL:
    def __init__(self, InputDim:int, predHiddenDim:list[int], num_layer=2, **args):
        self.InputDim = InputDim
        self.predHiddenDim = predHiddenDim
        self.num_layer = num_layer
        self.predictor = Predictor(InputDim, predHiddenDim)
        self.predictor_ = deepcopy(self.predictor)
        self.rate = 0.2

    def pretrain(self, X:np.ndarray, Y:np.ndarray, fold:int=2, batch_size:int=32, epochs=500, lr:float=1e-2, isLog=False, path='', log=None, mute=True):
        n = X.shape[0]
        firststepN = n - n // fold
        permutedIndice = np.random.permutation(n)
        self.X = X
        self.Y = Y
        X = X[permutedIndice]
        Y = Y[permutedIndice]
        firststepX = X[:firststepN]
        firststepY = Y[:firststepN]
        addX = X[firststepN:]
        addY = Y[firststepN:]
        self.predictor.train(firststepX, firststepY, batch_size, epochs // 2, lr, isLog, path, log, mute)
        self.predictor_ = deepcopy(self.predictor)
        self.predictor.train(self.X, self.Y, batch_size, epochs // 2, lr, isLog, path, log, mute)
        self.Xl, self.ll, self.w = addX, self.predictor_.predict(addX) - addY, np.ones(addX.shape[0])
        # return self.Xl, self.ll, self.w
        return self.X, self.predictor.predict(self.X) - self.Y

    def trainNext(self, X, Y, batch_size:int=32, epochs:int=100, lr:float=0.01, isLog=False, path='', log=None, mute=True):
        self.X = np.concatenate([self.X, X], axis=0)
        self.Y = np.concatenate([self.Y, Y], axis=0)
        self.predictor_ = deepcopy(self.predictor)
        self.predictor.train(self.X, self.Y, batch_size, epochs, lr, isLog, path, log, mute)
        self.Xl = np.concatenate([self.Xl, X], axis=0)
        self.ll = np.concatenate([self.ll, self.predictor_.predict(X) - Y], axis=0)
        self.w = np.concatenate([self.w*self.rate, np.ones(X.shape[0])], axis=0)
        # return self.Xl, self.ll, self.w
        return self.X, self.predictor.predict(self.X) - self.Y

    def selectNewFeatures(self, X, require, selection_method='lcmd', mute=True, naive=True, pred=None):
        if naive:
            weight_t = torch.ones((self.X.shape[0], 1))
            weight_p = torch.ones((X.shape[0], 1))
        else:
            st = pred.predict(self.X)
            sp = pred.predict(X)
            weight_t = torch.tensor(st.reshape((-1,1))).float()
            weight_p = torch.tensor(sp.reshape((-1,1))).float()
        train_data = TensorFeatureData(torch.tensor(self.X).float())
        pool_data = TensorFeatureData(torch.tensor(X).float())
        bs = BatchSelectorImpl([self.predictor.model], {'train': train_data, 'pool': pool_data}, torch.tensor(self.Y).float())
        if mute:
            with suppress_stdout():
                new_idxs, _ = bs.select(base_kernel='grad', kernel_transforms=[('rp', [512])], selection_method=selection_method, batch_size=require, weight_t=weight_t, weight_p=weight_p, nn_batch_size=10000)
        else:
            new_idxs, _ = bs.select(base_kernel='grad', kernel_transforms=[('rp', [512])], selection_method=selection_method, batch_size=require, weight_t=weight_t, weight_p=weight_p, nn_batch_size=10000)

        ind = new_idxs.numpy()
        mask = np.ones(X.shape[0], dtype=bool)
        mask[ind] = False
        requiredX, restX = X[ind], X[mask]
        return requiredX, restX

    def selectNewFeaturesXY(self, X, y, require, selection_method='lcmd', mute=True, naive=True, pred=None):
        if naive:
            weight_t = torch.ones((self.X.shape[0], 1))
            weight_p = torch.ones((X.shape[0], 1))
        else:
            # st = pred.predict(self.X)
            st = self.predictor.predict(self.X)-self.Y #pred.predict(self.X)
            sp = pred.predict(X)
            weight_t = torch.tensor(st.reshape((-1,1))).float()
            weight_p = torch.tensor(sp.reshape((-1,1))).float()
        train_data = TensorFeatureData(torch.tensor(self.X).float())
        pool_data = TensorFeatureData(torch.tensor(X).float())
        bs = BatchSelectorImpl([self.predictor.model], {'train': train_data, 'pool': pool_data}, torch.tensor(self.Y).float())
        if mute:
            with suppress_stdout():
                new_idxs, _ = bs.select(base_kernel='grad', kernel_transforms=[('rp', [512])], selection_method=selection_method, batch_size=require, weight_t=weight_t, weight_p=weight_p, nn_batch_size=10000)
        else:
            new_idxs, _ = bs.select(base_kernel='grad', kernel_transforms=[('rp', [512])], selection_method=selection_method, batch_size=require, weight_t=weight_t, weight_p=weight_p, nn_batch_size=10000)

        ind = new_idxs.numpy()
        mask = np.ones(X.shape[0], dtype=bool)
        mask[ind] = False
        requiredX, requiredy, restX, resty = X[ind], y[ind], X[mask], y[mask]
        return requiredX, requiredy, restX, resty

    def evaluatePredictor(self, testX, testY):
        return self.predictor.generateFeatureLoss(testX, testY)[-1].mean()

if __name__ == '__main__':
    def oracleLabel(X:np.ndarray):
        Y = np.abs(np.cos(X)).sum(-1) + np.random.normal(0, 1, X.shape[0]) * np.cos(X.sum(-1))
        Y = Y.reshape((-1, 1))
        return Y
    class wrapper:
        def __init__(self, p):
            self.p = p
        def predict(self, X):
            return self.p.predict(X).reshape((-1,1))

    seed = 10
    setseed(seed)
    n = 200
    require = 200
    d = 20
    X = np.random.normal(0, 1, (n, d))
    Y = oracleLabel(X)

    restX = np.random.normal(0, 1, (10*n, d))
    restX_ = restX.copy()
    testX = np.random.normal(0, 1, (10*n, d))
    testY = oracleLabel(testX)

    agbal = AGBAL(d, [100, 100])
    X_, l_ = agbal.pretrain(X, Y)
    pred = RandomForestRegressor(n_estimators=200, random_state=42)
    pred.fit(X_, l_.reshape(-1))
    wpred = wrapper(pred)
    lcmd = deepcopy(agbal)

    setseed(seed)
    loss1 = [agbal.evaluatePredictor(testX, testY)]
    print(f"AGBAL: {loss1[-1]:.4f}", end=' ')

    for i in range(5):
        requiredX, restX = agbal.selectNewFeatures(restX, require, selection_method='fw', mute=False, naive=False, pred=wpred)
        requiredY = oracleLabel(requiredX)
        X_, l_ = agbal.trainNext(requiredX, requiredY, mute=True, log=log, epochs=300, lr=1e-3)
        pred.fit(X_, l_.reshape(-1))
        wpred = wrapper(pred)
        loss1.append(agbal.evaluatePredictor(testX, testY))
        print(f"{loss1[-1]:.4f}", end=' ')
    print("#"*10)

    setseed(seed)
    restX = restX_.copy()
    loss2 = [lcmd.evaluatePredictor(testX, testY)]
    print(f"LCMD: {loss2[-1]:.4f}", end=' ')

    for i in range(5):
        requiredX, restX = lcmd.selectNewFeatures(restX, require, selection_method='fw', mute=True, naive=True)
        requiredY = oracleLabel(requiredX)
        lcmd.trainNext(requiredX, requiredY, mute=True, log=log, epochs=300, lr=1e-3)
        loss2.append(lcmd.evaluatePredictor(testX, testY))
        print(f"{loss2[-1]:.4f}", end=' ')
