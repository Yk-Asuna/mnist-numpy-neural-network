py# MNIST Classification with Numpy

## 1. Overview (概要)
本プロジェクトは、オライリー・ジャパンから刊行されている『ゼロから作るDeep Learning ― Pythonで学ぶディープラーニングの理論と実装』（以下、ゼロつく1）で学んだ内容をアウトプットすることを目的としている。

ゼロつく1で学んだ内容をもとに、NumPyを使用してニューラルネットワークを実装し、MNISTデータセットを用いた手書き数字の画像分類を行う。

また、複数の実験条件を設定し、それぞれの条件が認識精度に与える影響を比較・検証する。

## 2. Tech Stack (使用技術)
| 技術 | 用途・採用理由 |
|---|---|
| Python | 機械学習やデータ分析で広く利用されており、豊富なライブラリを活用できるため |
| NumPy | 多次元配列や行列演算を効率的に扱い、ニューラルネットワークの計算を実装できるため |
| Matplotlib | 実験結果をグラフとして可視化するため |
| scikit-learn | StratifiedKFoldによる層化交差検証を行うため |
| Kaggle Notebooks | クラウド上でモデルの学習や実験を実行・管理するため |

## 3. Implementation (実装内容)

### 3.1 Neural Network (ニューラルネットワーク)
今回は以下のネットワーク構成から成るMultiLayerNetを実装した。

```text
Affine(784 → 512)
 - BatchNormalization（有効時）
 - ReLU / Sigmoid
Affine(512 → 256)
 - BatchNormalization（有効時）
 - ReLU / Sigmoid
Affine(256 → 128)
 - BatchNormalization（有効時）
 - ReLU / Sigmoid
Affine(128 → 10)
```

隠れ層の重みの数を`[512, 256, 128]` と段階的にユニット数を減らしているのは、モデル全体のパラメータ数を抑えることを意図したものである。
また学習時の損失計算にはSoftmax-with-Lossを使用する。推論時にはAffine層の出力に対してargmaxを適用し、予測クラスを決定する。

### 3.2 Activation Functions（活性化関数）

以下の2種類の活性化関数を実装し、比較を行う。

- ReLU関数
- Sigmoid関数

### 3.3 Optimization（最適化）

最適化アルゴリズムにはAdamを採用した。

Adamは勾配の一次モーメントと二次モーメントを利用し、パラメータごとに適応的な学習率で更新を行う最適化手法である。幅広いニューラルネットワークで利用されていることから、今回の実装でも採用した。

### 3.4 Other Implementations（その他の実装）

以下のレイヤや処理を実装した。

- Affineレイヤ
- Softmax-with-Loss
- BatchNormalization

## 4. Experiments（実験内容）

### 4.1 Experimental Settings（実験条件）

各手法の影響を比較するため、以下の設定を基準条件とする。

| 項目 | 基準条件 |
|---|---|
| 活性化関数 | ReLU |
| 重み初期値 | He |
| BatchNormalization | あり |
| 学習率 | 0.001 |

この基準条件から1つの項目を変更し、それぞれの条件が認識精度に与える影響を比較する。

### 4.2 Activation Function Comparison（活性化関数の比較）

基準条件と比較して、活性化関数のみをSigmoidに変更する。

### 4.3 Weight Initialization Comparison（重み初期値の比較）

基準条件と比較して、重み初期値のみをXavierに変更する。

### 4.4 BatchNormalization Comparison （BatchNormalizationの比較）

基準条件と比較して、BatchNormalizationを無効にする。

### 4.5 Learning Rate Comparison（学習率の比較）

基準条件と比較して、学習率を以下の3種類に変更する。
- 0.01
- 0.0001
- 0.00001

### 4.6 Cross Validation（交差検証）

モデルを作成するにあたり、モデルの汎化性能を評価するため、学習データに対して6-fold Stratified Cross Validation（層化6分割交差検証）を実施した。

MNISTの学習データは60,000件である。これを6分割し、各Foldで50,000件を学習用データ、残りの10,000件を検証用データとして使用した。

各Foldでモデルの学習と検証を行い、これを合計6回実施した。

また、各Foldのラベルの分布が偏らないように、StratifiedKFoldを使用して層化分割を行った。

なお、最終的なパラメータファイルには、6つのFoldのうち検証精度が高かったFoldのモデルを採用している。そのため、全学習データを用いて再学習したモデルではない。

## 5. Results（実験結果）

各実験条件で学習したモデルについて、MNISTのテストデータを用いて認識精度を評価した。

### 5.1 Activation Function Comparison（活性化関数の比較）

![Activation Comparison](results/activation_comparison.png)

活性化関数を変更した結果、Sigmoidを使用したモデルは98.03%、ReLUを使用したモデルは97.23%の認識精度となった。

今回の実験では、Sigmoidを使用したモデルの方が0.80ポイント高い認識精度を示した。

### 5.2 Weight Initialization Comparison（重み初期値の比較）

![Weight Initialization Comparison](results/weight_init_comparison.png)

重み初期値を変更した結果、Xavierを使用したモデルは98.26%、Heを使用したモデルは97.23%の認識精度となった。

今回の実験では、Xavierを使用したモデルの方が1.03ポイント高い認識精度を示した。

### 5.3 BatchNormalization Comparison（BatchNormalizationの比較）

![BatchNormalization Comparison](results/batchnorm_comparison.png)

BatchNormalizationの有無を比較した結果、無効にしたモデルは98.13%、有効にしたモデルは97.23%の認識精度となった。

今回の実験では、BatchNormalizationを無効にしたモデルの方が0.90ポイント高い認識精度を示した。

### 5.4 Learning Rate Comparison（学習率の比較）

![Learning Rate Comparison](results/learning_rate_comparison.png)

学習率を変更した結果、以下の認識精度となった。

| 学習率 | 認識精度 |
|---|---:|
| 0.01 | 98.09% |
| 0.001 | 97.23% |
| 0.0001 | 97.89% |
| 0.00001 | 97.01% |

今回の実験では、学習率0.01を使用したモデルが最も高い認識精度を示した。

## 6. Discussion（考察）

### 6.1 Activation Function（活性化関数）

ReLU関数よりSigmoid関数の方が精度がよいという結果になった。ReLU関数の方が勾配消失が起こりづらいなどの理由から、ReLU関数の方が精度がよくなると予想していたので予想外の結果になっている。

### 6.2 Weight Initialization（重み初期値）

Xavierの初期値の方が認識精度がよかった。どちらのモデルも設定している活性化関数はReLU関数なので、Heの初期値の方が相性がよいはずなのだが、Xavierの初期値の方が精度がよかったので予想外の結果である。

### 6.3 BatchNormalization

BatchNormalizationがない方が精度がよかった。基本的にBatchNormalizationがある方が精度がよいと考えていたのでこちらも予想外の結果である。

### 6.4 Learning Rate（学習率）

最も学習率が高い0.01が精度がよかった。これは予想通りの結果である。今回はエポック数が30と少なかったので、学習率が低いモデルは損失関数が最小となる位置に近づけなかったのではないかと考える。

### 6.5 Limitations（実験上の制約）

今回の実験では、基準条件から一つの項目だけを変更する方法で比較を行った。

この方法では各項目の影響を確認しやすい一方で、複数の条件が組み合わさった場合の相互作用までは十分に検証できない。

また、今回の結果は特定のデータ分割や乱数シード、学習条件に基づくものである。そのため、今回の結果だけで特定の活性化関数や重み初期値などが常に優れているとは結論づけられない。

今回の実験結果は、設定した条件の範囲内で得られた比較結果として扱う。

## 7. How to Run（実行方法）

### 7.1 Requirements（必要なライブラリ）

- Python 3.x
- NumPy
- Matplotlib
- scikit-learn

必要なライブラリは以下のコマンドでインストールできる。

```bash
pip install numpy matplotlib scikit-learn
```

### 7.2 Dataset Preparation（データセットの準備）

MNISTデータセットを使用する。
本プロジェクトでは、dataset/mnist.py に定義されている load_mnist() を利用してデータセットを読み込む。データセットがローカルに存在しない場合は、自動的にダウンロード・変換を行い、dataset/mnist.pkl として保存する。

### 7.3 Execution Steps（実行手順）

1. GitHubからリポジトリをCloneする。

```bash
git clone [リポジトリURL]
```

2. プロジェクトのディレクトリに移動する。

```bash
cd mnist-numpy-neural-network
```

3. 必要なライブラリをインストールする。

```bash
pip install numpy matplotlib scikit-learn
```
4. params フォルダに配置されている学習済みモデルのパラメータファイルを使用する。

5. 以下のコマンドでテストデータによる精度評価を実行する。

```bash
python mnist_test.py
```

6. 実行が完了すると、`results`フォルダには以下のファイルが生成される。

-`test_accuracy.csv`: 各モデルのテスト精度
-`activation_comparison.png`: 活性化関数の比較グラフ
-`weight_init_comparison.png`: 重み初期値の比較グラフ
-`batchnorm_comparison.png`: BatchNormalizationの比較グラフ
-`learning_rate_comparison.png`: 学習率の比較グラフ

## 8. References（参考資料）

### Books（書籍）
- 斎藤 康毅 『ゼロから作るDeep Learning Pythonで学ぶディープラーニングの理論と実装』 オライリー・ジャパン
- 石原祥太郎・村田秀樹 『実践 Data Scienceシリーズ Pythonで始めるKaggleスタートブック』