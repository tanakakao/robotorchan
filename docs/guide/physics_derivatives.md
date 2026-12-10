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
一次偏微分のみを対象とし、高階・方向微分、任意の物理平均との統合、
自動的な BO/AL 探索インターフェースは今後の対応です。
