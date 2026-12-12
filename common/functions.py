import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    out = np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

    return out

def cross_entropy_error(y, t):
    if y.ndim == 1:
        y.reshape(1,y.size)
        t.reshape(1,t.size)

    # 教師データがone-hot-vectorだった場合、正解ラベルのインデックスに変換
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]
    return -np.sum(np.log( y[np.arange(batch_size), t] + 1e-7 )) / batch_size