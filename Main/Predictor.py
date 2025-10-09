from tools import *
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from copy import deepcopy
from engression import engression

class Predictor(nn.Module):
    def __init__(self, inputDim:int, hiddenDim:list[int]):
        """
        :param inputDim: int
        :param hiddenDim: list of length 2
        """
        super(Predictor, self).__init__()
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.layer_sizes = [inputDim] + hiddenDim + [1]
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
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=learning_rate)

        for epoch in range(epochs):
            ttloss = 0
            t = 0
            for inputs, targets in dataloader:
                outputs = self(inputs)
                loss = criterion(outputs, targets)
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

if __name__ == '__main__':
    setseed(0)
    n = 500
    d = 5
    X = np.random.normal(0, 1, (n, d))
    Y = X.sum(-1) + np.random.normal(0, 1, n) * np.cos(X.sum(-1))
    Y = Y.reshape((-1, 1))

    pred = Predictor(d, [10,10])
    pred.train(X, Y, epochs=200, mute=False, log=log)

    engX, engS = pred.generateFeatureLoss(X, Y)
    engX, engS = torch.tensor(engX).float(), torch.tensor(engS).float()
    engr = engression(engX, engS, noise_dim=d, lr=1e-3, num_epochs=2000)

    testX = np.random.normal(0, 1, (n, d))
    yhat1 = pred.predict(testX)
    grad = pred.getGrad(testX)
    pred.train(X, Y, epochs=200, mute=False, log=log)
    yhat2 = pred.predict(testX)
