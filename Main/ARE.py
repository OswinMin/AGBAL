from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from scipy.stats import multivariate_normal
from typing import Union
from tools import *
from DRE import *

class ARE:
    def __init__(self, X1, Y1, X2, Y2, n_est=100, caliN:Union[int,float]=0.5):
        self.X1 = X1
        self.Y1 = Y1
        self.X2 = X2
        self.Y2 = Y2
        XY1 = np.concatenate((self.X1, self.Y1.reshape((-1,1))), axis=1)
        XY2 = np.concatenate((self.X2, self.Y2.reshape((-1,1))), axis=1)
        self.dre = DRE(XY1, XY2, n_est=n_est, caliN=caliN)
        # self.pred = RandomForestRegressor(n_estimators=rfr_nest)
        # self.pred.fit(X2, Y2, sample_weight=self.dre.ratio(XY2))

    # def predict(self, X):
    #     return self.pred.predict(X)
    def ratio(self, X, Y):
        XY = np.concatenate((X, Y.reshape((-1,1))), axis=1)
        return self.dre.ratio(XY)