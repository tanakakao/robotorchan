# 関数値・偏微分観測の実装ガイド

[理論](../theory/physics_derivatives.md)と[Notebook 95](../../examples/notebooks/95_physics_derivatives.ipynb)を参照してください。

DerivativeObservationKernel は GPyTorch の RBFKernelGrad または
Matern52KernelGrad を利用し、観測された成分だけを抽出します。
既存 SingleTaskGP の covar_module に指定し、ScaleKernel で振幅を学習できます。
入力末尾に観測番号を追加します。0 は関数値、1 は最初の偏微分、
d は最後の偏微分です。異なる点で異なる種類を観測でき、
欠けた観測は行を作らず、NaN を渡しません。

derivative_inputs は末尾の番号を構成します。DerivativeConstantMean は
関数値に学習可能な定数平均、偏微分にゼロを返します。
通常の定数平均をそのまま微分行に適用してはいけません。
既知の観測分散は train_Yvar に各行ごとに指定します。

座標変換は既存 AffinePhysicsCoordinates の固定尺度を利用します。
空間入力は利用者がモデル座標へ変換し、番号は変換しません。
derivative_targets は関数値・物理偏微分・既知分散を共通の出力尺度で
変換します。カーネルは微分共分散に入力尺度の連鎖律を適用します。
通常の outcome_transform と input_transform は使わず、明示的に変換します。
物理単位へ戻すとき、値のみ出力オフセットを加えます。

この実装は native の点ごとに交互配置された完全共分散を構成した後、
必要な行・列を選択する方式です。欠損観測に対応しますが、
高次元・大規模では完全行列のメモリ消費が課題となります。
この形式は一次偏微分専用です。方向微分・二階方向微分には以下の形式を使用します。


## 方向微分と二階微分

differential_inputs は空間入力、微分次数（0, 1, 2）、物理方向ベクトルを連結します。
次数0は値、1は方向微分、2は同一方向の二階微分です。
DirectionalDerivativeRBFKernel は RBF の解析的微分共分散を直接評価し、
全 Hessian ブロックを構成しません。既存 ScaleKernel と組み合わせられます。
方向は自動正規化せず、座標尺度と長さ尺度を適用します。
任意の三階以上の微分、Matérn の二階微分は対象外です。混合二階観測は後述します。
derivative_targets の kind には次数を渡し、値だけにオフセットを適用します。
方向・次数は連続 BO の探索対象に含めません。

## 物理平均と加法残差

DifferentialPhysicsMean は既存 PhysicsMean を内包し、物理モデルの
値または対応する微分を自動微分で評価します。
directional=False は従来の偏微分番号形式、True は方向・次数形式です。
物理モデルは各入力行に独立に作用する微分可能なスカラー関数とします。
学習パラメータを持つ場合は Module として登録します。
予測時の no_grad 環境でも内部微分を評価しますが inference_mode は対象外です。
この平均と微分残差共分散の組合せが加法 Δ 学習に対応します。
乗法・確率的物理補正や任意の非定常カーネルの微分はまだ対象外です。

## 混合二階微分

mixed_derivative_inputs は異なる二つの物理方向を指定する単一観測を構築します。
二つの座標軸を与えれば混合偏微分です。通常方向形式と併用する場合は
extend_differential_inputs で通常行を拡張形式にそろえます。
学習・予測およびカーネルの交差共分散評価では入力列数を同一にします。
GPyTorch の公開カーネル呼び出しは異なる列数を受け付けないため、
通常形式と拡張形式を混ぜる際は両方を拡張形式に統一します。合成した複数の観測へ分解しないため、
各行の観測雑音は従来通り一つの分散です。
DifferentialPhysicsMean の directional=True も拡張形式を受け取ります。

## 疎変分推論

SingleTaskVariationalGP に微分共分散と対応する平均を渡せます。
値のみの誘導入力を明示的に与え、learn_inducing_points=False にします。
通常の入力・出力変換を使わず、微分観測の単位を事前に合わせます。
ミニバッチ学習と事後予測を既存 fit と posterior で行います。
今回の検証は一次偏微分形式と通常方向形式の固定値誘導点、
共通ガウス雑音を対象とします。異分散微分尤度、連続位置だけを
学習する誘導点、全種類の観測構成についての性能保証は含みません。

## BO・AL・Study での利用

微分 GP は既存 create_model で構成します。BoTorch の
FixedFeatureAcquisitionFunction で観測番号を 0 に固定すれば、
通常の qLogExpectedImprovement を物理設計変数だけで最適化できます。
best_f は関数値観測のみから計算し、微分値を含めません。
方向形式を使用する場合は次数と全方向成分を固定します。
観測値はモデルと同じ尺度にそろえます。

既存 qPosteriorVariance を同様に固定すると、関数値または指定した
偏微分の不確実性を評価できます。これらは各観測量の周辺分散を
最大化する基準であり、異なる単位の分散を直接比較する測定種別選択や
微分観測による関数値の情報利得ではありません。

Study には既存の model と acquisition の callable を渡します。
model builder は Study の関数値履歴と別途用意した補助微分データを
結合して新しい GP を構築し、acquisition builder は model と best_f を
受け取って観測番号を固定します。探索空間は通常の設計変数のみです。
今回の例は最大化・固定補助微分・値観測の ask/tell です。
補助データの更新・符号・座標尺度は利用者の責任で整合させます。
微分観測の履歴管理や同時測定計画を Study に新設しません。
一般の先読み獲得関数、非同期 pending、最小化の符号変換は
この例の検証範囲外です。

Exact GP の既知ノイズ構成では条件付け時の新規観測分散を明示します。
Fantasize の既定雑音は観測種別ごとの物理ノイズを自動判定しないため、
異分散の場合は新規測定の雑音を適切に指定する必要があります。
