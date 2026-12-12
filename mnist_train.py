from dataset.mnist import load_mnist
from collections import OrderedDict
from sklearn.model_selection import StratifiedKFold
import pickle
import numpy as np
from common.multi_layer_net import MultiLayerNet
from common.trainer import Trainer

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=False)
print(x_train.shape)

skf = StratifiedKFold(
    n_splits = 6,
    shuffle = True,
    random_state = 42
)

experiment_config = {
    'activation': 'relu',
    'weight_init': 'relu',
    'use_batchNorm': True,
    'optimizer': 'adam',
    'lr': 0.00001
}

validation_accuracies = []

best_val_acc = 0.0
best_fold = 0

for fold, (train_idx, val_idx) in enumerate(skf.split(x_train, t_train), start=1):
    print(f"\n============================ Fold{fold} / 6 =============================================")
    
    x_fold_train = x_train[train_idx]
    t_fold_train = t_train[train_idx]
    x_fold_val = x_train[val_idx]
    t_fold_val = t_train[val_idx]

    network = MultiLayerNet(input_size=784, 
                            hidden_size_list=[512, 256, 128], 
                            output_size=10,
                            activation = experiment_config['activation'], 
                            weight_init_std = experiment_config['weight_init'], 
                            use_batchNorm = experiment_config['use_batchNorm'])
    trainer = Trainer(network, 
                      x_fold_train, t_fold_train, x_fold_val, t_fold_val, 
                      epochs=30,
                      mini_batch_size=100, 
                      optimizer = experiment_config['optimizer'], 
                      optimizer_param={'lr':experiment_config['lr']},
                      verbose=False)

    val_acc = trainer.train()
    validation_accuracies.append(val_acc)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_fold = fold

        activation = experiment_config['activation']
        weight_init = experiment_config['weight_init']
        batch_norm = 'bn' if experiment_config['use_batchNorm'] else 'no_bn'
        lr = experiment_config['lr']
        optimizer = experiment_config['optimizer']

        file_name  = (
            f"mnist_{activation}_{weight_init}_"
            f"{batch_norm}_{optimizer}_lr{lr}.pkl"
        ) 
        
        # file_path = os.path.join('/kaggle/working', file_name)
        # network.save_params(file_path) 
        network.save_params(file_name)
               


mean_acc = np.mean(validation_accuracies)
std_acc = np.std(validation_accuracies)

print("\n==================== 6-Fold Cross Validation Result ======================================")

for fold, acc in enumerate(validation_accuracies, start=1):
    print(f"Fold {fold}: {acc:.4f}")

print(f"平均検証精度: {mean_acc:.4f}")
print(f"標準偏差: {std_acc: .4f}")
print(f"最高精度: {best_val_acc:.4f}")
print(f"最高精度のfold: {best_fold}")
print("Saved Network Parameters! " + str(file_name))