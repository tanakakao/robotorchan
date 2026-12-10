# 物理カーネルと対称性の実装ガイド

[理論](../theory/physics_kernels.md)と[Notebook 94](../../examples/notebooks/94_physics_kernels.ipynb)を参照してください。
各カーネルは既存GPの covar_module に渡す構成です。

| API | 用途 |
| --- | --- |
| PhysicalFeatureKernel | 物理特徴量上の基礎カーネル |
| FiniteGroupInvariantKernel | 有限直交行列群によるスカラー不変性 |
| PhysicalGibbsKernel | 正の局所長さ尺度による非定常共分散 |

PhysicalFeatureKernel は逆座標変換後の入力を特徴写像に渡します。
DimensionlessFeatures もそのまま使用できます。基礎カーネルの長さ尺度は特徴空間の単位です。
特徴写像は点・バッチ軸を保存し、同じ dtype/device の有限テンソルを返します。

FiniteGroupInvariantKernel は恒等元、直交性、重複のないこと、積に対する閉性を検証します。
行列は物理座標の原点を中心に作用し、基礎カーネルは物理座標を受け取ります。
二重平均は群要素数の二乗回のカーネル評価を行い、密行列を生成します。
有限群のみを対象とし、平均関数も不変にする必要があります。
反射・置換の対象軸は物理的に同じ単位または適切に無次元化された軸とします。

PhysicalGibbsKernel は物理座標上で点ごとの正のスカラー長さ尺度を評価します。
対角分散は1で、振幅は通常の ScaleKernel で調整できます。
単一の等方的局所尺度を対象とし、異方的な行列尺度は含みません。

これらは出力を自動標準化しません。基礎カーネルと振幅はモデル出力単位で設定します。
ベクトル場の同変性、Green 関数、発散・回転制約のカーネルは別の構成として扱います。
