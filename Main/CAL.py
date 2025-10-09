import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tools import *
from Predictor import *
from sklearn.neighbors import NearestNeighbors
#CoresetActiveLearning
class CAL:
    def __init__(self, predictor:Predictor, X:np.ndarray, Y:np.ndarray):
        self.predictor = deepcopy(predictor)
        self.X = X
        self.Y = Y
        self.fit(self.X)

    def fit(self, X):
        self.nn = NearestNeighbors(n_neighbors=1).fit(X)

    def loadPredictor(self, predictor:Predictor):
        self.predictor = deepcopy(predictor)

    def trainNext(self, X, Y, batch_size:int=32, epochs:int=100, lr:float=0.01, isLog=False, path='', log=None, mute=True):
        self.X = np.concatenate([self.X, X], axis=0)
        self.Y = np.concatenate([self.Y, Y], axis=0)
        self.predictor.train(self.X, self.Y, batch_size, epochs, lr, isLog, path, log, mute)
        self.fit(self.X)

    def selectNewFeatures(self, X:np.ndarray, require:int=100):
        """
        :param X:
        :param require: i.e. 10% of total unlabeled quantity
        :return:
        """
        distances, _ = self.nn.kneighbors(X)
        dis_ind = distances[:, 0].argsort()[::-1]
        requiredX, restX = X[dis_ind[:require]], X[dis_ind[require:]]
        return requiredX, restX

    def evaluatePredictor(self, testX, testY):
        return self.predictor.generateFeatureLoss(testX, testY)[-1].mean()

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
    restX = np.random.normal(0, 1, (10*n, d))
    testX = np.random.normal(0, 1, (10*n, d))
    testY = oracleLabel(testX)

    predictor = Predictor(d, [10,10])
    predictor.train(X, Y, 32, 1000, .01, log=log, mute=False)
    cal = CoresetActiveLearning(predictor, X, Y)
    loss = [cal.evaluatePredictor(testX, testY)]

    while restX.shape[0] > 0:
        requiredX, restX = cal.selectNewFeatures(restX, require=require)
        requiredY = oracleLabel(requiredX)
        cal.trainNext(requiredX, requiredY, mute=False, log=log, epochs=200, learning_rate=0.01)
        loss.append(cal.evaluatePredictor(testX, testY))

    print(loss)