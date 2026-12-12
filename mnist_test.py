import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from dataset.mnist import load_mnist
from common.multi_layer_net import MultiLayerNet

# =========================================
# 1.データの読み込み
# =========================================

# テストデータのみ使用
(_,_), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=False)

print("テストデータ数: ", x_test.shape[0])

# =========================================
# 2.保存先設定
# =========================================

# mnist_test.py が存在するフォルダを取得
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


MODEL_DIR = os.path.join(BASE_DIR, 'params')
RESULT_DIR = os.path.join(BASE_DIR, 'results')

os.makedirs(RESULT_DIR, exist_ok=True)

# =========================================
# 3.実験条件
# =========================================

experiment_configs = [
    {
        'activation': 'relu',
        'weight_init': 'relu',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.001
    },
    {
        'activation': 'sigmoid',
        'weight_init': 'relu',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.001
    },
    {
        'activation': 'relu',
        'weight_init': 'sigmoid',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.001
    },
    {
        'activation': 'relu',
        'weight_init': 'relu',
        'use_batchNorm': False,
        'optimizer': 'adam',
        'lr': 0.001
    },
    {
        'activation': 'relu',
        'weight_init': 'relu',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.01
    },
    {
        'activation': 'relu',
        'weight_init': 'relu',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.0001
    },
    {
        'activation': 'relu',
        'weight_init': 'relu',
        'use_batchNorm': True,
        'optimizer': 'adam',
        'lr': 0.00001
    }
]

# =========================================
# 4.モデル読み込み・精度評価
# =========================================

results = []

for config in experiment_configs:
    activation = config['activation']
    weight_init = config['weight_init']
    batch_norm = 'bn' if config['use_batchNorm'] else 'no_bn'
    optimizer = config['optimizer']
    lr = config['lr']

    # ファイル名を動的に生成
    file_name = (
        f"mnist_{activation}_{weight_init}_"
        f"{batch_norm}_{optimizer}_lr{lr}.pkl"
    )

    file_path = os.path.join(MODEL_DIR, file_name)

    print(f"\nモデル読み込み: {file_name}")

    # ネットワーク生成
    network = MultiLayerNet(
        input_size = 784,
        hidden_size_list = [512, 256, 128],
        output_size = 10,
        activation = activation,
        weight_init_std = weight_init,
        use_batchNorm = config['use_batchNorm']
    )

    # 学習済みパラメータ読み込み
    network.load_params(file_path)

    # テストデータで精度評価
    accuracy = network.accuracy(x_test, t_test)

    print(f"テスト精度: {accuracy:.4f}")

    results.append({
        'file_name': file_name,
        'activation': activation,
        'weight_init': weight_init,
        'batchNorm': config['use_batchNorm'],
        'optimizer': optimizer,
        'learning_rate': lr,
        'accuracy': accuracy
    })

# =========================================
# 5.CSV保存
# =========================================

csv_path = os.path.join(
    RESULT_DIR,
    "test_accuracy.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(
        f,
        fieldnames = results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\ncsv保存完了: ", csv_path)

# =========================================
# 6.グラフ作成用関数
# =========================================

def save_comparison_graph(
        labels,
        accuracies,
        title,
        xlabel,
        file_name
):
    plt.figure(figsize=(8,5))

    bars = plt.bar(
        labels,
        np.array(accuracies) * 100
    )

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Test Accuracy (%)")

    plt.ylim(0,100)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    # 棒グラフの上に精度を表示
    for bar, accuracy in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{accuracy * 100:.2f}%",
            ha = "center",
            va = "bottom"
        )

    plt.tight_layout()

    save_path = os.path.join(
        RESULT_DIR,
        file_name
    )

    plt.savefig(
        save_path,
        dpi = 200,
        bbox_inches = "tight"
    )

    plt.close()

    print("グラフ保存完了:", save_path)

# =========================================
# 7.比較用の結果抽出
# =========================================

def find_accuracy(**conditions):
    for result in results:
        if all(
            result[key] == value
            for key, value in conditions.items()
        ):
            return result['accuracy']

    raise ValueError(f"該当するモデルがありません: {conditions}" )

# =========================================
# 8.活性化関数の比較
# =========================================

activation_labels = [
    "ReLU",
    "Sigmoid"
]

activation_accuracies = [
    find_accuracy(activation = "relu", weight_init = "relu",
                  batchNorm = True, learning_rate = 0.001),

    find_accuracy(activation = "sigmoid", weight_init = "relu",
                  batchNorm = True, learning_rate = 0.001)
]

save_comparison_graph(
    activation_labels,
    activation_accuracies,
    "Activation Function Comparison",
    "Activation Function",
    "activation_comparison.png"
)

# =========================================
# 9.重み初期値の比較
# =========================================

weight_init_labels = [
    "He",
    "Xavier"
]

weight_init_accuracies = [
    find_accuracy(weight_init="relu", activation="relu",
                  batchNorm=True, learning_rate=0.001),

    find_accuracy(weight_init="sigmoid", activation="relu",
                  batchNorm=True, learning_rate=0.001)
]

save_comparison_graph(
    weight_init_labels,
    weight_init_accuracies,
    "Weight Initialization Comparison",
    "Weight Initialization",
    "weight_init_comparison.png"
)

# =========================================
# 10.BatchNormalizationの比較
# =========================================

batchnorm_labels = [
    "With BN",
    "Without BN"
]

batchnorm_accuracies = [
    find_accuracy(batchNorm=True, activation="relu",
                  weight_init="relu", learning_rate=0.001),

    find_accuracy(batchNorm=False, activation="relu",
                  weight_init="relu", learning_rate=0.001)
]

save_comparison_graph(
    batchnorm_labels,
    batchnorm_accuracies,
    "BatchNormalization Comparison",
    "BatchNormalization",
    "batchnorm_comparison.png"
)

# =========================================
# 11.学習率の比較
# =========================================

learning_rate_labels = [
    "0.01",
    "0.001",
    "0.0001",
    "0.00001"
]

learning_rate_accuracies = [
    find_accuracy(learning_rate=0.01),
    find_accuracy(learning_rate=0.001),
    find_accuracy(learning_rate=0.0001),
    find_accuracy(learning_rate=0.00001)
]

save_comparison_graph(
    learning_rate_labels,
    learning_rate_accuracies,
    "Learning Rate Comparison",
    "Learning Rate",
    "learning_rate_comparison.png"
)

print("\nすべての評価・グラフ作成が完了しました！")