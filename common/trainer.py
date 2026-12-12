from common.optimizer import *

class Trainer:
    """
    ニューラルネットワークの訓練を行うクラス

    verbose: 学習状況を表示するかどうか
    evaluate_sample_num_per_epoch: エポックごとの精度計算に使用するデータ数 (Integer型)
                                   Noneの場合は全件
    """
    def __init__(self, network, x_train, t_train,x_val, t_val,
                epochs=20, mini_batch_size=100,
                optimizer='SGD', optimizer_param={'lr':0.01},
                evaluate_sample_num_per_epoch=None, verbose=True):
        self.network = network
        self.verbose = verbose
        self.x_train = x_train
        self.t_train = t_train
        self.x_val = x_val
        self.t_val = t_val
        self.epochs = epochs
        self.batch_size = mini_batch_size
        self.evaluate_sample_num_per_epoch = evaluate_sample_num_per_epoch

        # optimizer
        optimizer_class_dict = {'adam': Adam}
        self.optimizer = optimizer_class_dict[optimizer.lower()](**optimizer_param)

        self.train_size = x_train.shape[0]
        self.iter_per_epoch = max(int(np.ceil(self.train_size/self.batch_size)), 1)
        self.max_iter = int(epochs*self.iter_per_epoch)
        self.current_iter = 0
        self.current_epoch = 0

        self.train_loss_list = []
        self.train_acc_list = []
        self.val_acc_list = []

    def train_step(self):
        batch_mask = np.random.choice(self.train_size, self.batch_size)
        x_batch = self.x_train[batch_mask]
        t_batch = self.t_train[batch_mask]

        grads = self.network.gradient(x_batch, t_batch)
        self.optimizer.update(self.network.params, grads)

        loss = self.network.loss(x_batch,t_batch)
        self.train_loss_list.append(loss)
        if self.verbose:
            print("train loss: " + str(loss))

        if (self.current_iter + 1) % self.iter_per_epoch == 0:
            self.current_epoch += 1

            x_train_sample, t_train_sample = self.x_train, self.t_train
            x_val_sample, t_val_sample = self.x_val, self.t_val
        
            if not self.evaluate_sample_num_per_epoch is None:
                t = self.evaluate_sample_num_per_epoch
                x_train_sample, t_train_sample = self.x_train[:t], self.t_train[:t]
                x_val_sample, t_val_sample = self.x_val[:t], self.t_val[:t]

            train_acc = self.network.accuracy(x_train_sample, t_train_sample)
            val_acc = self.network.accuracy(x_val_sample, t_val_sample)
            
            self.train_acc_list.append(train_acc)
            self.val_acc_list.append(val_acc)

            if self.verbose:
                print("==== epoch: " +str(self.current_epoch) + ', train acc: ' 
                      +str(train_acc) + ', val acc: ' +str(val_acc) + '=====')
        self.current_iter += 1

    def train(self):
        for i in range(self.max_iter):
            self.train_step()

        val_acc = self.network.accuracy(self.x_val, self.t_val)

        if self.verbose:
            print('================================ Final Validation Accuracy ===========================================')
            print('val acc: ' + str(val_acc))

        return val_acc