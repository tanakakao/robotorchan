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
置き換えてはいけません。確率変数同士の乗法や非ガウス事後分布は対象外です。
