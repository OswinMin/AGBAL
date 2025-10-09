from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from scipy.stats import multivariate_normal
from typing import Union
from tools import *

class DRE:
    def __init__(self, X1, X2, n_est=100, caliN:Union[int,float]=0.5):
        super().__init__()
        self.X1 = X1
        self.X2 = X2
        self.pred = RandomForestRegressor(n_estimators=n_est)
        if type(caliN) is int:
            X1_, X1 = self.splitX(self.X1, caliN)
            X2_, X2 = self.splitX(self.X2, caliN)
        else:
            X1_, X1 = self.splitX(self.X1, int(caliN * len(self.X1)))
            X2_, X2 = self.splitX(self.X2, int(caliN * len(self.X2)))
        self.pred.fit(*self.combdata(X1, X2))
        self.calibrator = LogisticRegression(class_weight='balanced', solver='lbfgs')
        self.calibrate(X1_, X2_)

    def splitX(self, X, n):
        X = X[np.random.permutation(len(X))]
        return X[:n], X[n:]

    def combdata(self, X1, X2):
        X = np.concatenate((X1, X2), axis=0)
        Y = np.concatenate((np.ones(X1.shape[0]), np.zeros(X2.shape[0])), axis=0)
        weight = np.concatenate((np.ones(X1.shape[0])/X1.shape[0], np.ones(X2.shape[0])/X2.shape[0]), axis=0)
        return X, Y, weight

    def calibrate(self, X1, X2):
        Yhat1, Y1 = self.pred.predict(X1),  np.ones(X1.shape[0])
        Yhat2, Y2 = self.pred.predict(X2), np.zeros(X2.shape[0])
        Yhat = np.concatenate((Yhat1, Yhat2), axis=0)
        Y = np.concatenate((Y1, Y2), axis=0)
        self.calibrator.fit(Yhat.reshape((-1,1)), Y)

    def predict(self, X:np.ndarray):
        return self.calibrator.predict_proba(self.pred.predict(X).reshape((-1,1)))

    def predict_calibrate(self, XS):
        """
        :param XS:
        :return: n*2 0类概率和1类概率
        """
        Yhat = self.predict(XS)
        return self.calibrator.predict_proba(Yhat)

    def ratio(self, X):
        prob = self.predict(X)
        return prob[:, 1] / prob[:, 0]

if __name__ == '__main__':
    def generateGaussian(loc, sigma, d, n):
        X = np.random.normal(loc=loc, scale=1, size=(n, d)) * sigma
        return X
    def ratio(X, loc1, loc2, sigma1, sigma2):
        d = X.shape[1]
        logr = multivariate_normal.logpdf(X, mean=np.ones(d) * loc1, cov=np.eye(d) * sigma1 ** 2) - multivariate_normal.logpdf(X, mean=np.ones(d) * loc2, cov=np.eye(d) * sigma2 ** 2)
        return np.exp(logr)

    np.random.seed(0)
    n = 1000
    d = 10
    X1 = generateGaussian(loc=0, sigma=1, d=d, n=n)
    X2 = generateGaussian(loc=0, sigma=2**0.5, d=d, n=n)
    X = generateGaussian(loc=0, sigma=2**0.5, d=d, n=10*n)

    dre = DRE(X1, X2, 300, 0.1)
    print(np.abs(dre.ratio(X)-ratio(X, 0,0,1,2**0.5)).mean())
