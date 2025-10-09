import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from tools import *
from Predictor import *

class MVPredictor(nn.Module):
    def __init__(self, inputDim:int, hiddenDim:list[int]):
        """
        :param inputDim: int
        :param hiddenDim: list of length 2
        """
        super(MVPredictor, self).__init__()
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.layer_sizes = [inputDim] + hiddenDim + [2]
        self.layers = []
        for i in range(len(self.layer_sizes) - 1):
            self.layers.append(nn.Linear(self.layer_sizes[i], self.layer_sizes[i + 1]))
            if i < len(self.layer_sizes) - 2:
                self.layers.append(nn.LeakyReLU())
        self.model = nn.Sequential(*self.layers)
        self.last_layer = self.model[-1]

    def forward(self, x:torch.Tensor):
        """
        :param x: n*inputDim
        :return: n*1
        """
        return self.model(x)

    def predict(self, x:np.ndarray):
        """
        :param x: n*inputDim
        :return: n*1 np.ndarray
        """
        return self.forward(torch.tensor(x).float()).detach().numpy()

    def train(self, X:np.ndarray, Y:np.ndarray, batch_size:int=32, epochs:int=100, learning_rate:float=0.01, isLog=False, path='', log=None, mute=True):
        """
        Use X, Y train a simple predictor
        :param X: n*inputDim
        :param Y: n*1
        :param batch_size:
        :param epochs:
        :param learning_rate:
        :return: No return
        """
        X_tensor = torch.tensor(X, dtype=torch.float32)
        Y_tensor = torch.tensor(Y, dtype=torch.float32)
        dataset = TensorDataset(X_tensor, Y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            ttloss = 0
            t = 0
            for inputs, targets in dataloader:
                # targets : b*1, outputs : b*2 第一个是均值第二个是方差
                outputs = self(inputs)
                loss = torch.log_(outputs[:, 1]**2).sum() / 2 + ((targets - outputs[:, [0]])**2/(2*outputs[:, [1]]**2)).sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                ttloss += loss.item()
                t += 1
            if not mute:
                if epoch % (epochs // 10) == max((epochs // 10) - 1, 1):
                    log(f'Training Predictor Epoch [{epoch + 1}/{epochs}], Loss: {ttloss / t:.4f}', path, isLog)

    def generateFeatureLoss(self, X:np.ndarray, Y:np.ndarray):
        Yhat = self.predict(X)
        Score = np.abs(Yhat - Y)
        return torch.tensor(X).float(), torch.tensor(Score).float()

    def copy(self):
        return deepcopy(self)

    def freezePrev(self):
        for param in self.parameters():
            param.requires_grad = False
        for param in self.last_layer.parameters():
            param.requires_grad = True

    def defreeze(self):
        for param in self.parameters():
            param.requires_grad = True

    def getGrad(self, x, k:int=1):
        criterion = nn.MSELoss()
        x = torch.tensor(x).float()
        grad = np.zeros(x.shape[0])
        y = self.forward(x).detach().repeat_interleave(k, dim=0) + torch.tensor(np.random.normal(0,1,(x.shape[0]*k,1))).float()
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        for i in range(x.shape[0]):
            ys = y[i*k:(i+1)*k,:]
            for rep in range(k):
                l = criterion(self(x[[i],:]), ys[[rep]])
                l.backward()
                f = torch.sum(torch.abs(self.last_layer.weight.grad))+torch.sum(torch.abs(self.last_layer.bias.grad))
                optimizer.zero_grad()
                grad[i] += f.item()
        self.defreeze()
        return grad

    def adversial_samples(self, X, Y, epsilon=0.05):
        for param in self.parameters():
            param.requires_grad = False
        X_tensor = torch.tensor(X, dtype=torch.float32, requires_grad=True)
        Y_tensor = torch.tensor(Y, dtype=torch.float32)
        outputs = self(X_tensor)
        loss = torch.log_(outputs[:, 1] ** 2).mean() / 2 + ((Y_tensor - outputs[:, [0]]) ** 2 / (2 * outputs[:, [1]] ** 2)).mean()
        loss.backward()
        X_ = X + epsilon*X_tensor.grad.detach().numpy()
        for param in self.parameters():
            param.requires_grad = True
        return np.concatenate([X, X_], axis=0), np.concatenate([Y, Y], axis=0)


# Deep ensembles
class DeepEns:
    def __init__(self, predictor:Predictor, X:np.ndarray, Y:np.ndarray, m:int):
        self.predictor = deepcopy(predictor)
        self.X = X
        self.Y = Y
        self.m = m
        self.mvPred = [MVPredictor(self.predictor.inputDim, self.predictor.hiddenDim) for _ in range(m)]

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

    def selectNewFeatures(self, X:np.ndarray, require:int=100, batch_size:int=64, epoches=30, lr=0.005, epsilon:float=0.05):
        """
        :param X:
        :param require: i.e. 10% of total unlabeled quantity
        :return:
        """
        muList = []
        sigmaList = []
        for i in range(self.m):
            mv = self.mvPred[i]
            X_, Y_ = mv.adversial_samples(self.X, self.Y, epsilon)
            mv.train(X_, Y_, batch_size=batch_size, epochs=epoches, learning_rate=lr, mute=True)
            para = mv(torch.tensor(X, dtype=torch.float32)).detach().numpy()
            muList.append(para[:, [0]])
            sigmaList.append(para[:, [1]]**2)
        muA = np.concatenate(muList, axis=1)
        sigmaA = np.concatenate(sigmaList, axis=1)
        mu = muA.mean(-1)
        sigma = sigmaA.mean(-1) + (muA**2).mean(-1) - mu**2
        unc_ind = sigma.argsort()[::-1]
        requiredX, restX = X[unc_ind[:require]], X[unc_ind[require:]]
        return requiredX, restX

    def selectNewFeaturesXY(self, X:np.ndarray, y:np.ndarray, require:int=100, batch_size:int=64, epoches=30, lr=0.005, epsilon:float=0.05):
        """
        :param X:
        :param require: i.e. 10% of total unlabeled quantity
        :return:
        """
        muList = []
        sigmaList = []
        for i in range(self.m):
            mv = self.mvPred[i]
            X_, Y_ = mv.adversial_samples(self.X, self.Y, epsilon)
            mv.train(X_, Y_, batch_size=batch_size, epochs=epoches, learning_rate=lr, mute=True)
            para = mv(torch.tensor(X, dtype=torch.float32)).detach().numpy()
            muList.append(para[:, [0]])
            sigmaList.append(para[:, [1]]**2)
        muA = np.concatenate(muList, axis=1)
        sigmaA = np.concatenate(sigmaList, axis=1)
        mu = muA.mean(-1)
        sigma = sigmaA.mean(-1) + (muA**2).mean(-1) - mu**2
        unc_ind = sigma.argsort()[::-1]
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
    predictor.train(X, Y, 32, 300, .01, log=log, mute=False)
    deepen = DeepEns(predictor, X, Y, 3)
    loss = [deepen.evaluatePredictor(testX, testY)]

    while restX.shape[0] > 0:
        requiredX, restX = deepen.selectNewFeatures(restX, require=require)
        requiredY = oracleLabel(requiredX)
        deepen.trainNext(requiredX, requiredY, mute=True, log=log, epochs=100, lr=0.01)
        loss.append(deepen.evaluatePredictor(testX, testY))
        print(loss)