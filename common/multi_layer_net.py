from common.layers import *
from common.gradient import numerical_gradient
from collections import OrderedDict
import pickle

class MultiLayerNet:
    """
    affine(1*28*28=784 → 512) - batchNorm - sigmoid/relu -
    affine(512 → 256) - batchNorm - sigmoid/relu -
    affine(256 → 128) - batchNorm - sigmoid/relu-
    affine(128 → 10) - softmax
    """

    def __init__(self, input_size, hidden_size_list, output_size, activation='relu',
                weight_init_std='relu', use_batchNorm=False):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size_list = hidden_size_list
        self.hidden_layer_num = len(hidden_size_list)
        self.use_batchNorm = use_batchNorm
        self.params = {}

        # 重みの初期化
        self.__init_weight(weight_init_std)

        # レイヤの生成
        activation_layer = {'sigmoid': Sigmoid, 'relu':Relu}
        self.layers = OrderedDict()
        for idx in range(1, self.hidden_layer_num+1):
            self.layers['Affine'+str(idx)] = Affine(self.params['W'+str(idx)], self.params['b'+str(idx)])

            # BatchNormalizationを使う場合、パラメータであるβとγを初期化
            if use_batchNorm:
                self.params['gamma'+str(idx)] = np.ones(hidden_size_list[idx-1])
                self.params['beta'+str(idx)] = np.zeros(hidden_size_list[idx-1])
                self.params['running_var'+str(idx)] = np.ones(hidden_size_list[idx-1])
                self.params['running_mean'+str(idx)] = np.zeros(hidden_size_list[idx-1])
                self.layers['BatchNorm'+str(idx)] = BatchNormalization(self.params['gamma'+str(idx)], self.params['beta'+str(idx)], running_var=self.params['running_var'+str(idx)], running_mean=self.params['running_mean'+str(idx)])

            self.layers['activation_function'+str(idx)] = activation_layer[activation]()

        idx = self.hidden_layer_num + 1
        self.layers['Affine'+str(idx)] = Affine(self.params['W'+str(idx)], self.params['b'+str(idx)])
        self.last_layer = SoftmaxWithLoss()

    def __init_weight(self, weight_init_std):
        """
        重みの初期値設定
        """
        all_size_list = [self.input_size] + self.hidden_size_list + [self.output_size]
        for idx in range(1, len(all_size_list)):
            scale = weight_init_std
            if str(weight_init_std).lower() in ('relu', 'he'):
                scale = np.sqrt(2.0 / all_size_list[idx - 1]) # ReLUのときはHeの初期値
            elif str(weight_init_std).lower() in ('sigmoid', 'xavier'):
                scale = np.sqrt(1.0 / all_size_list[idx - 1]) # SigmoidのときはXavierの初期値

            self.params['W'+str(idx)] = scale * np.random.randn(all_size_list[idx-1], all_size_list[idx])
            self.params['b'+str(idx)] = np.zeros(all_size_list[idx])

    def predict(self, x, train_flg=False):
        for key, layer in self.layers.items():
            if "BatchNorm" in key:
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)

        return x

    def loss(self, x, t, train_flg=False):
        y = self.predict(x, train_flg)
        return self.last_layer.forward(y,t)

    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1:
            t=np.argmax(t, axis=1)

        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    def numerical_gradient(self, x, t):
        """
        勾配を求める（数値微分）
        """

        loss_W = lambda W: self.loss(x, t, train_flg=False)

        grads = {}
        for idx in range(1, self.hidden_layer_num + 2):
            grads['W'+str(idx)] = numerical_gradient(loss_W, self.params['W'+str(idx)])
            grads['b'+str(idx)] = numerical_gradient(loss_W, self.params['b'+str(idx)])

            if self.use_batchNorm and idx != self.hidden_layer_num + 1:
                grads['gamma'+str(idx)] = numerical_gradient(loss_W, self.params['gamma'+str(idx)])
                grads['beta'+str(idx)] = numerical_gradient(loss_W, self.params['beta'+str(idx)])

        return grads

    def gradient(self, x, t):
        # forward
        self.loss(x, t, train_flg=True)

        # backward
        dout = 1
        dout = self.last_layer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()

        for layer in layers:
            dout = layer.backward(dout)

        # 設定
        grads = {}

        for idx in range(1, self.hidden_layer_num + 2):
            grads['W'+str(idx)] = self.layers['Affine'+str(idx)].dW
            grads['b'+str(idx)] = self.layers['Affine'+str(idx)].db

            if self.use_batchNorm and idx != self.hidden_layer_num + 1:
                grads['gamma'+str(idx)] = self.layers['BatchNorm'+str(idx)].dgamma
                grads['beta'+str(idx)] = self.layers['BatchNorm'+str(idx)].dbeta

        return grads

    def save_params(self, file_name="multi_layer.pkl"):
        
        # BatchNormalizationの統計量を最新状態にする
        if self.use_batchNorm:
            for idx in range(1, self.hidden_layer_num + 1):                
                self.params['running_mean' + str(idx)] = self.layers['BatchNorm' + str(idx)].running_mean
                self.params['running_var' + str(idx)] = self.layers['BatchNorm' + str(idx)].running_var

        params = {}
        for key, val in self.params.items():
            params[key] = val
        
        with open(file_name, 'wb') as f:
            pickle.dump(params, f)

    def load_params(self, file_name="multi_layer.pkl"):
        print("読み込もうとしているファイル名:", file_name)

        with open(file_name, 'rb') as f:
            params = pickle.load(f)

        for key, val in params.items():
            self.params[key] = val

        for idx in range(1, self.hidden_layer_num + 2):
            self.layers['Affine'+str(idx)].W = params['W'+str(idx)]
            self.layers['Affine'+str(idx)].b = params['b'+str(idx)]

            if self.use_batchNorm and idx <= self.hidden_layer_num:
                self.layers['BatchNorm'+str(idx)].gamma = params['gamma'+str(idx)]
                self.layers['BatchNorm'+str(idx)].beta = params['beta'+str(idx)]
                self.layers['BatchNorm'+str(idx)].running_var = params['running_var'+str(idx)]
                self.layers['BatchNorm'+str(idx)].running_mean = params['running_mean'+str(idx)]