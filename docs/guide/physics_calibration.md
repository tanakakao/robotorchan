# Bayesian calibration 利用ガイド

[理論](../theory/physics_calibration.md)では逆問題、GP 残差の周辺化、
事後推論、識別可能性と不確実性伝播を説明します。

欠測を含む観測、GP 順モデル、尤度を使わない推論については、[逆問題の実装ガイド](38_inverse_problems.md)で既存の校正からの移行手順を確認できます。

## 校正問題の構築

単一応答の物理モデルとゼロ平均 GP 残差を組み合わせます。
入力は (n, d)、観測は (n,) です。ノイズは標準偏差ではなく分散を指定します。
次の例では傾きと残差の対数分散を同時推定します。

実行可能な校正と事後予測の例は [Notebook 97](../../examples/notebooks/97_physics_calibration.ipynb) の第1節を参照してください。

MAP の勾配ノルムを確認してください。Laplace は正定値曲率を要求し、
非正定値の場合は例外となります。正定値でも近似精度は保証されません。
カーネルは密な正定値観測共分散を構成できる必要があります。
条件付き予測は既定では正定値共分散を要求します。密な予測格子で丸め誤差が生じる場合は conditional_prediction の jitter を出力分散単位で明示できます。許容値を超える負の固有値は拒否し、微小な負の固有値のみ補正してから指定の対角 jitter を加えます。これは観測ノイズではなく、特異な潜在分布を厳密に保持する方法でもありません。

## 推論方式と診断

| API | 用途・注意 |
| --- | --- |
| fit_calibration_map | 微分可能な対数密度の点推定 |
| calibration_laplace | 内部停留点の局所ガウス近似 |
| sample_calibration_mcmc | 勾配不要の Metropolis 法。提案尺度を調整する |
| fit_calibration_variational | 対角ガウス近似。相関や多峰性に注意 |
| calibration_split_rhat | 古典的 split R-hat。収束を保証しない |
| calibration_identifiability | 平均応答の局所感度 SVD。高次元では `full_matrices=False` で右特異ベクトルを縮約可能。`strict=True` は入力から切り離された応答を拒否 |
| calibration_prior_sensitivity | 代替事前分布ごとの MAP |
| calibration_posterior_sensitivity | 代替事前分布ごとの事後標本 |
| sample_calibration_prediction | 混合予測分布の同時標本 |

MCMC の initial は (chains, parameters) または (parameters,) です。
出力標本は (chains, draws, parameters) です。異なる初期値の複数チェーン、
受容率、トレース、事前分布感度を確認します。
VI の ELBO 履歴は定数項を省略した相対値です。
推論法の選択は計算時間だけでなく事後分布の形状も考慮します。

PhysicalParameter.value_from_raw は状態を変更せず物理値へ変換し、
raw_log_prior は登録済み物理 prior に変換 Jacobian を加えます。
非制約座標の MAP と物理座標の MAP は区別します。
推論コールバックでモジュールの状態を上書きしないでください。

校正の公開結果型は、点推定の `CalibrationResult`、MCMC の
`CalibrationMCMCResult`、変分近似の `CalibrationVIResult`、
識別性診断の `CalibrationIdentifiability` です。
`calibration_predictive_moments` は予測モーメントを `CalibrationPredictiveMoments` にまとめます。
`gaussian_calibration_log_likelihood` はガウス観測尤度の計算部品です。

## 既存 GP・BO・AL との接続

校正点推定を固定した物理平均を既存 SingleTaskGP に渡す方法は
[基礎ガイド](physics_informed_foundation.md)と同じです。
物理単位を維持する場合は outcome_transform=None とし、
標準化する場合は対応する座標変換を用います。

候補生成までの実行例は [Notebook 97](../../examples/notebooks/97_physics_calibration.ipynb) の第2節を参照してください。

この例は点推定を固定する plug-in 方式です。残差カーネルは再学習され、
校正パラメータの事後分布全体を BoTorch posterior に渡すものではありません。
同じデータによる校正と残差学習は完全ベイズ推論と同等ではなく、
予測不確実性を過小評価し得ます。
混合分布の標本とモーメントは別の校正 API で利用できますが、
任意の既存獲得関数、fantasize、Study との直接互換を保証しません。
パラメータ情報獲得を目的とする AL は応答の分散探索とは区別します。

## 適用上の限界

局所感度のランクだけでは GP 残差との交絡を解消できません。
代替事前分布、独立測定、外挿検証を併用してください。
一般の非ガウス尤度、多出力校正、HMC/NUTS、完全共分散 VI は
現時点の専用校正 API の対象外です。
