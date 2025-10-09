import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tools import *
from Predictor import *

# Dropout uncertainty
class DUAL:
    def __init__(self, predictor:Predictor, X:np.ndarray, Y:np.ndarray, dropname=None):
        self.predictor = deepcopy(predictor)
        self.X = X
        self.Y = Y
        self.dropname = dropname

    def trainNext(self, X, Y, batch_size:int=32, epochs:int=100, lr:float=0.01, isLog=False, path='', log=None, mute=True):
        self.X = np.concatenate([self.X, X], axis=0)
        self.Y = np.concatenate([self.Y, Y], axis=0)
        self.predictor.train(self.X, self.Y, batch_size, epochs, lr, isLog, path, log, mute)

    def evaluatePredictor(self, testX, testY):
        return self.predictor.generateFeatureLoss(testX, testY)[-1].mean()

    def loadPredictor(self, predictor:Predictor):
        self.predictor = deepcopy(predictor)

    def add_dropout(self, dropout_p=0.5, layer_name='fc1'):
        layers = []
        for name, module in self.predictor.model.named_children():
            layers.append(module)
            if name == layer_name:  # 在指定层后插入Dropout
                layers.append(nn.Dropout(p=dropout_p))
        return nn.Sequential(*layers)

    def selectNewFeatures(self, X:np.ndarray, require:int=100, rep_num:int=20, dropout_p=.05):
        """
        :param X:
        :param require: i.e. 10% of total unlabeled quantity
        :return:
        """
        drop_pred = self.add_dropout(dropout_p=dropout_p, layer_name=self.dropname)
        res = np.zeros((X.shape[0], rep_num))
        for rep in range(rep_num):
            res[:, rep] = drop_pred.forward(torch.tensor(X).float()).detach().numpy().reshape(-1)
        unc_ind = res.std(-1).argsort()
        requiredX, restX = X[unc_ind[:require]], X[unc_ind[require:]]
        return requiredX, restX

    def selectNewFeaturesXY(self, X:np.ndarray, y:np.ndarray, require:int=100, rep_num:int=20, dropout_p=.05):
        """
        :param X:
        :param require: i.e. 10% of total unlabeled quantity
        :return:
        """
        drop_pred = self.add_dropout(dropout_p=dropout_p, layer_name=self.dropname)
        res = np.zeros((X.shape[0], rep_num))
        for rep in range(rep_num):
            res[:, rep] = drop_pred.forward(torch.tensor(X).float()).detach().numpy().reshape(-1)
        unc_ind = res.std(-1).argsort()[::-1]
        requiredX, requiredy, restX, resty = X[unc_ind[:require]], y[unc_ind[:require]], X[unc_ind[require:]], y[unc_ind[require:]]
        return requiredX, requiredy, restX, resty

if __name__ == '__main__':
    def oracleLabel(X:np.ndarray):
        Y = X.sum(-1) + np.random.normal(0, 1, X.shape[0]) * np.cos(X.sum(-1))
        Y = Y.reshape((-1, 1))
        return Y

    setseed(1)
    require = n = 500
    d = 5
    X = np.random.normal(0, 1, (n, d))
    Y = oracleLabel(X)
    restX = np.random.normal(0, 1, (3*n, d))
    testX = np.random.normal(0, 1, (3*n, d))
    testY = oracleLabel(testX)

    predictor = Predictor(d, [10,10])
    predictor.train(X, Y, 32, 1000, .01, log=log, mute=False)
    dual = DUAL(predictor, X, Y, '2')
    loss = [dual.evaluatePredictor(testX, testY)]

    while restX.shape[0] > 0:
        requiredX, restX = dual.selectNewFeatures(restX, require=require)
        requiredY = oracleLabel(requiredX)
        dual.trainNext(requiredX, requiredY, mute=False, log=log, epochs=100, lr=0.01)
        loss.append(dual.evaluatePredictor(testX, testY))

    print(loss)