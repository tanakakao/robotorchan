# Gray-box GP と残差学習の実装ガイド

[理論](../theory/physics_discrepancy.md)と[Notebook 93](../../examples/notebooks/93_physics_discrepancy.ipynb)を併読してください。
既存の SingleTaskGP、PhysicsMean、PhysicalParameter を組み合わせます。

| 構成 | API | 意味 |
| --- | --- | --- |
| 加法 | PhysicsMean + 通常カーネル | 物理平均と加法残差 |
| アフィン | AffinePhysicalLaw + PhysicsMean | 定数・入力依存の決定論的補正 |
| 乗法 | ModulatedResidualKernel | 決定論的物理量で残差共分散を変調 |
| 確率的物理予測 | PhysicalCovarianceKernel + 残差カーネル | 独立なガウス過程の共分散和 |

AffinePhysicalLaw の scale と offset はスカラー、PhysicalParameter、または
物理入力を受けて (..., n) を返す関数です。学習可能な関数は Module に登録します。
補正は物理単位で行い、PhysicsMean がモデル単位への変換を担当します。

ModulatedResidualKernel は無次元残差のカーネルと物理単位の重みを受け取ります。
重みは符号付きでも構いません。重みがゼロの点では残差分散もゼロです。
物理出力の標準偏差で重みを割るため、座標は平均関数と整合させます。
この実装は共分散を密行列にするため、大規模近似への適用は別途評価が必要です。

PhysicalCovarianceKernel は物理座標の2入力を受けるコールバックを使用します。
diag=False では (..., n, m)、diag=True では (..., n) の共分散を返します。
入力と同じ dtype/device を維持し、対称性と半正定値性はコールバック側の契約です。
独立な残差との和は通常のカーネル加算を使います。相関付き物理予測は独立和で
置き換えてはいけません。


## 共有潜在過程と確率的な乗法補正

SharedLatentResidualKernel は物理側と残差側の負荷関数 a,b と共通カーネルを受け取り、
(a+b)h の共分散を構成します。独立残差は別の通常カーネルとして加えます。
物理単位の負荷を出力スケールで割ります。符号付き負荷で正・負の相関を表現します。
任意の交差共分散を受け取る API ではなく、共有潜在過程による構造化されたモデルです。
合成応答の事後分布を扱い、個別成分の事後同定を自動で行うものではありません。

independent_product_moments は独立な確率ベクトル G と Δ の G(1+Δ) に対する
厳密な平均・共分散を計算します。これをガウス事後分布として扱うことは近似です。
multiply_correction_samples は同時入力点を含むペアのサンプルを変換します。
依存する成分では同じ同時分布から抽出したペアを渡します。両 API は予測分布の
合成であり、積を観測した場合の非ガウス尤度による学習や条件付けは行いません。

## モデル互換性と物理式の誤指定

固定座標の変調カーネルは通常の SingleTaskVariationalGP にも渡せます。
混合変数では MixedSingleTaskGP の平均関数でアフィン補正を使用できます。
カーネル全体を変調する場合は既存の混合共分散生成関数と SingleTaskGP を組み合わせます。
後者はネイティブ MixedSingleTaskGP のカテゴリ管理契約とは区別します。
モデル単体の state_dict の再構築では、物理関数の構造も利用者が一致させます。

物理式が近似的に正しい場合、係数が偏る場合、真の傾向と逆方向の場合を
[比較スクリプト](../../benchmarks/surrogates/physics_discrepancy.py)で評価します。
同一の観測点とノイズを用い、補間・外挿の RMSE、MAE、潜在真値の NLPD、
95%区間被覆率・区間幅を記録します。乗法残差はゼロ近傍で過小な不確実性を
与える可能性があり、物理知識が誤っているときの優位性は保証されません。

## 積観測からの変分学習

product_expected_log_likelihood は独立な変分周辺分布を仮定し、
観測 y=G(1+Δ)+ε のガウス観測尤度の期待値を解析計算します。
潜在応答の積をガウス化せず、既存の SingleTaskVariationalGP を2つ組み合わせ、
各 variational_strategy の KL と合わせて最適化できます。
Notebook 93 に全バッチの学習例があります。入力・出力は共通の物理単位、
残差は無次元とし、観測ノイズ分散を既知とします。
積観測後の真の事後依存性を平均場近似は再現しません。
一般的な自動 fit、Fantasize、獲得関数への直接接続はこの目的関数の対応範囲外です。

## 物理知識を利用したベイズ最適化

物理平均を持つ既存 SingleTaskGP の posterior は通常の BO と同じ契約を持つ。
単目的最大化では LogExpectedImprovement などをそのまま使い、
best_f は物理予測ではなく観測された実験目的値から構成する。
確定的な物理制約は optimize_acqf の nonlinear_inequality_constraints
または線形制約に渡す。非線形不等式は実行可能側で非負とし、
BoTorch backend では実行可能な初期点を用意する。
制約に不確実性がある場合は確定的な候補制約と区別し、
観測モデルの事後分布から実行可能性を評価する。
物理モデルが不正確な場合には探索を誤誘導する可能性がある。

```python
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from robotorchan.models import SingleTaskGP
from robotorchan.optim import optimize_acqf
from robotorchan.physics import PhysicsMean

X = torch.tensor([[0.1, 0.1], [0.3, 0.4], [0.5, 0.5]], dtype=torch.double)
Y = X.sum(-1, keepdim=True)  # synthetic experimental observations
model = SingleTaskGP(X, Y, mean_module=PhysicsMean(lambda x: x.sum(-1)),
                     outcome_transform=None)
model.fit()
acq = LogExpectedImprovement(model, best_f=Y.max())
candidate, value = optimize_acqf(
    acq, X.new_tensor([[0., 0.], [1., 1.]]), q=1,
    num_restarts=2, raw_samples=None, batch_initial_conditions=X[:2, None, :],
    nonlinear_inequality_constraints=((lambda x: 0.64 - x.square().sum(), True),),
)
```

この例では固定物理平均、単一出力、q=1、微分可能な確定制約を使用する。
物理平均と候補制約は同じ物理座標で評価する。
