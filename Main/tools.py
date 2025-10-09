import os
import sys
import numpy as np
import torch
from scipy.special import gamma
from contextlib import contextmanager

@contextmanager
def suppress_stdout():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
def log(s, path, islog):
    if islog:
        with open(path, 'a') as f:
            f.write(s+'\n')
    else:
        print(s)

def log_(s, path, islog):
    if islog:
        with open(path, 'a') as f:
            f.write(s)
    else:
        print(s, end='')

def setseed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

def checkDir(path):
    if not os.path.exists(path):
        try:
            os.mkdir(path)
        except:
            pass

def relog(path):
    with open(path, 'w') as f:
        f.write('')

def hypersphere_volume(d, r):
    """
    计算d维超球半径为r的体积
    :param d: 维度 (标量或数组)
    :param r: 半径 (标量或数组)
    :return: 体积 (标量或数组)
    """
    # 使用numpy的广播机制支持向量化计算
    numerator = (np.pi ** (d / 2)) * (r ** d)
    denominator = gamma(d / 2 + 1)
    return numerator / denominator

def multivariate_normal_density(x, mu, sigma):
    """
    计算d维正态分布的密度函数
    :param x: 数据点 (n x d)
    :param mu: 均值向量 (1 x d)
    :param sigma: 标准差 (标量)
    :return: 密度值 (n,)
    """
    n, d = x.shape
    # 计算常数项
    const = 1 / ((2 * np.pi * sigma**2) ** (d / 2))
    # 计算指数项
    diff = x - mu.reshape((1,-1))  # n x d
    squared_norm = np.sum(diff**2, axis=1)  # n,
    exp_term = np.exp(-squared_norm / (2 * sigma**2))
    # 返回密度
    return const * exp_term

def wasserstein_distance(a:np.ndarray, b:np.ndarray):
    sorted_a = np.sort(a)
    sorted_b = np.sort(b)
    return np.mean(np.abs(sorted_a - sorted_b))

def selectFromIndice(X, Y, requiredIndice, restIndice):
    requiredX, requiredY = X[requiredIndice], Y[requiredIndice]
    restX, restY = X[restIndice], Y[restIndice]
    return requiredX, requiredY, restX, restY