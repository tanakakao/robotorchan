# Physics-informed Multi-Fidelity 利用ガイド

[理論](../theory/physics_multifidelity.md)と
[Notebook 98](../../examples/notebooks/98_physics_multifidelity.ipynb) を参照してください。

## モデル選択と入力契約

| 構成 | 使用条件 |
| --- | --- |
| SingleTaskMultiFidelityGP / MixedSingleTaskMultiFidelityGP + PhysicsMean | 連続忠実度、標準 fidelity kernel |
| FidelityBias | 目標忠実度で消失する決定論的追加バイアス |
| autoregressive_fidelity_kernel + SingleTaskGP | 整数で符号化された順序付き離散忠実度 |
| NonlinearFidelityPredictor | 独立に学習した段階 GP の非線形事後伝播 |
| NonlinearFidelityModel | 固定目標忠実度の経験的 posterior を使う MC BO |
| GaussianCalibration | 明示的な物理パラメータと階層残差の校正 |

物理平均は物理単位とモデル単位を整合させます。
標準化しない場合は outcome_transform=None を指定し、標準化する場合は
AffinePhysicsCoordinates と対応する変換を使用してください。
入力の忠実度列も物理座標へ正しく戻す必要があります。
FidelityBias の power は正の整数で、target は物理座標です。

離散階層では忠実度を 0,1,... と符号化します。
基底カーネルの active_dims は設計列に限定し、各階層で別モジュールを使います。
autoregressive_fidelity_kernel は完全な共分散なので通常の SingleTaskGP に渡します。
標準 Multi-Fidelity カーネルに重ねないでください。
伝播係数は数値、PhysicalParameter、または入力依存関数です。
関数は同一設計で忠実度コードによらず同じ値を返す契約です。
離散忠実度は列挙や固定特徴で選択し、連続緩和しません。

階層間の伝播係数を表す公開部品は `AutoregressiveFidelityLoading` です。
離散忠実度の共分散構築は autoregressive_fidelity_kernel と区別します。

## 非線形階層の学習と予測

段階ごとに SingleTaskGP 等を学習します。
最初の GP は設計入力、次の GP は設計入力と直前の応答を連結した入力です。
nonlinear_fidelity_training_inputs で利用可能な下位応答を連結できます。
下位モデルの平均を使う場合は学習入力の不確実性を無視する近似です。
学習済み段階を NonlinearFidelityPredictor に渡し、eval 後に sample_paths を呼びます。
出力は (samples, q, 1) で、同時点間の相関を保持します。
base_samples を指定すると同一乱数を利用できます。

NonlinearFidelityModel は設計変数のみを受け取る固定目標レベルの
BoTorch Model アダプターです。経験的 EnsemblePosterior を返します。
IndexSampler と MC 獲得関数を利用し、seed と標本数を調整してください。
ガウス解析獲得関数、fantasize、観測ノイズ付き posterior、同時学習、
非線形階層での評価忠実度選択は現在の対応範囲外です。
共通乱数は有限標本の最適化を安定化しますが、異なる q や入力集合で
単一の大域サンプル関数を構成する保証はありません。

## BO・AL・費用と校正

標準ガウス型 Multi-Fidelity GP では、目標忠実度を固定した LogEI、
目標への射影を用いる qMultiFidelityKnowledgeGradient、
目標点集合を使う qJointExpectedPredictiveInformationGain を利用できます。
費用モデルや観測ノイズは物理モデルと別に指定します。
TemporalCostAwareAcquisition は delay を省略すると非負情報量／総費用になります。
費用制約を満たす候補だけを評価し、実費と予算を更新してください。
詳細は[既存の費用考慮型ガイド](../optimization/multifidelity-cost-aware.md)を参照します。

GaussianCalibration の平均・共分散コールバックに忠実度列を含めることで
物理パラメータの校正と目標忠実度の予測ができます。
[校正ガイド](physics_calibration.md)の推論座標と不確実性伝播の契約を維持します。
校正の混合事後分布を通常のガウス KG にそのまま渡せるとは限りません。

Notebook 98 は合成データを用いた実行例です。
一般の非線形逆問題、非線形階層の完全ベイズ学習、費用最適方策の保証は対象外です。
