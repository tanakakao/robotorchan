# 物理ダイナミクスと時系列GP

[理論](../theory/physics_temporal.md) | [Notebook 100](../../examples/notebooks/100_physics_temporal.ipynb)

## APIの選択

| 目的 | API |
| --- | --- |
| 時間依存ODEの積分 | physical_rollout |
| 固定積分グリッドの物理平均 | PhysicalTrajectory |
| 状態遷移・微分平均 | PhysicalTransition |
| 非定常線形SDEの同時モーメント | PhysicalLinearDynamics |
| 初期状態・係数の同時伝播 | physical_trajectory_forecast |
| 微分GPのEuler軌道予測 | physical_rate_forecast |

## 1. 物理軌道と残差GP

PhysicalTrajectory の RHS は (time, state) を受け取り状態変化率を返す。
initial_state は状態ベクトル、integration_times は厳密に増加する物理時刻。
component と time_dim で状態成分と入力列を選ぶ。積分グリッド外の時刻は拒否する。
PhysicsMean と既存GPを使用し、物理出力単位なら outcome_transform=None とする。
固定座標変換を使う際は平均関数とGP変換を整合させる。
学習可能係数は RHS の登録済みモジュールで保持する。
固定グリッドの線形補間は節点で滑らかではない。

## 2. 状態遷移・微分残差

PhysicalTransition の入力は [state, time, duration, controls]。
rate_only=True の場合は duration を除く。RHS はバッチ対応の
(time, state, controls) を受け取る。controls は区間内で一定。
状態遷移モデルは次状態を学習し、既存の recursive_forecast に接続する。
微分モデルは微分値を学習し、physical_rate_forecast に渡す。
後者は陽的Eulerで、controls は積分区間数に対応する。
観測雑音をプロセス雑音として扱わない。num_samples=0 の分散は局所条件付き分散。
複数出力の共分散順序はモデルの契約に合わせる。

## 3. 確率的物理軌道

PhysicalLinearDynamics は F、diffusion、H を指定し、初期平均と初期共分散を
joint_moments に渡す。返却値は (n,m) の平均と点優先 (n*m,n*m) 共分散。
初期時刻も含み、観測雑音や観測更新は含まない。
physical_trajectory_forecast は対応する (draws,d) 初期状態と
(draws,p) 係数のサンプルを受け取る。MCMCのチェーン軸は事前に平坦化する。
同時事後分布を使うときサンプルの組を崩さない。
discrepancy は (times,path,theta) を受け取る状態レベルの同時残差サンプル。
初期状態にも補正が加わるため、初期条件を固定する場合はそこで残差をゼロにする。
物理軌道自体の誤差と残差GPを重複して計上しない。

## 4. 横断利用と評価

固定物理平均付き変分GPは既存 StreamingVariationalGP に接続できる。
ストリーミング中は物理平均とカーネルを固定する。
時空間残差は make_spatiotemporal_kernel で構成する。
学習、将来予測、独立起点での評価は既存時系列APIを使用する。
[時系列予測](temporal_forecasting.md) と [オンラインGP](temporal_online_gp.md) を参照。
実行手順はNotebook 100にまとめる。

## 5. データ同化

[データ同化の理論](../theory/physics_data_assimilation.md) を参照。

extended_kalman_filter は初期平均・共分散と厳密に増加する時刻、
状態遷移、観測関数、離散プロセス共分散、観測共分散を受け取る。
状態遷移とプロセス共分散の引数は (state, previous_time, current_time)、
観測関数の引数は (state, time)。状態遷移と観測関数は状態について微分可能とする。
観測の NaN 成分は更新から除外する。物理パラメータは状態に追加できる。
PhysicalLinearDynamics.discretize の離散共分散を利用できる。
KalmanResult を返し、予測共分散が正則なら既存の kalman_smoother に接続できる。
平滑化は未来の観測を利用するため逐次予測の評価には使用しない。
実装: src/robotorchan/physics/data_assimilation/extended_kalman.py

ensemble_assimilation は同じ状態遷移・観測関数・共分散の契約を使用する。
ensemble_size=None は等重みの 2*d 点による cubature 方式であり、
unscented_parameters=(alpha, beta, kappa) を指定すると重み付きUKFとなる。
この指定と ensemble_size は併用できない。負の共分散重みにより数値的な
不定性が生じる場合がある。ensemble_size に正整数を指定すると確率的EnKFとなる。
generator により乱数を制御できる。EnsembleAssimilationResult の
ensembles は確率的方式でのみ返される。いずれも微分不要の推定処理である。
実装: src/robotorchan/physics/data_assimilation/ensemble.py

多峰性や非ガウス観測には既存の bootstrap_particle_filter を使用できる。
初期粒子は最初の観測時刻の事前分布から生成する。
transition は粒子行列、前時刻の行番号、generator を受け取り、
observation_log_prob は粒子行列、観測行、現在の行番号を受け取る。
部分欠損の処理は尤度関数側で行う。完全欠損行は既存フィルタが処理する。
実装: src/robotorchan/temporal/particle_filter.py

## 6. 変分データ同化

variational_assimilation は背景平均・背景共分散、観測窓、状態遷移と観測関数を
受け取り、既存のMAP最適化を用いて状態軌道を推定する。
process_covariance=None は強拘束方式であり、初期状態だけを最適化する。
process_covariance に正定値の離散共分散 (d,d) を指定すると弱拘束方式となり、
全時刻の状態を最適化する。共分散は全区間で共通であり、時間間隔に応じた
連続拡散強度の自動変換は行わない。背景・観測共分散も正定値とする。
単一時刻の窓は3D-Varに対応する。NaNの観測成分は除外する。
結果の trajectory は (n,d)、optimization はMAP診断を保持する。
弱拘束方式の optimization.mode は点優先で平坦化した全状態、
強拘束方式では初期状態である。最適化の収束診断を確認する。
事後共分散を直接返す機能ではなく、窓全体を使用する非因果的な状態推定である。
実装: src/robotorchan/physics/data_assimilation/variational.py

## 7. 残差の逐次更新と設備間適応

sequential_discrepancy_update は残差で学習済みの単一出力 Exact GP と
固定物理モデルを受け取る。各行について観測前の予測を保存し、観測値から
物理予測を引いた残差で条件付けする。NaN 観測は更新しない。
入力の順序は呼び出し側が管理する。返却分散は潜在残差の分散であり、
観測雑音や物理モデルの不確実性は含めない。ハイパーパラメータは固定する。
固定雑音モデルでは observation_variance を指定する。
実装: src/robotorchan/physics/online_discrepancy.py

physical_domain_kernel は共通残差カーネルと設備ごとの独立残差カーネルを
合成する。設備コードは 0 から始まる整数とし、domain_dim で指定する。
各カーネルの active_dims は設備コードを除外する。入力変換で設備コードを
変更しないこと。既存 GP の共分散として使用し、対象設備の観測で逐次更新する。
共通残差が設備間で共有可能であることは仮定であり、負の転移がないことを
保証しない。未知設備の追加にはカーネルの再構成が必要となる。
実装: src/robotorchan/physics/domain_adaptation.py

変分同化の結果型は `VariationalAssimilationResult`、
残差の逐次更新の結果型は `OnlineDiscrepancyResult` です。
同化結果と更新後の残差モデルは同じ契約ではありません。

## 8. 状態遷移残差と比較評価

transition_discrepancy_data は状態列から [前状態, 前時刻, 時間間隔] の
入力と次状態の物理予測との差を構成する。完全な前状態と対象成分の
次状態が利用可能な区間だけを採用する。フィルタ推定値を代入する場合は
入力誤差と残差間の相関を無視した近似となる。
GPで補正した遷移平均と状態平均で評価した潜在残差分散は、
ensemble_assimilation の transition と process_covariance に接続できる。
これは時刻間のGP相関を保持する厳密な同時状態・GP推定ではない。

Notebook 100 の第5〜7節では、合成データによるフィルタ比較、
一次反応の濃度と速度定数の同時推定、設備間の残差転移を実行する。
定量比較には次の実装を利用する。

- src/robotorchan/benchmarks/physics/assimilation.py
- src/robotorchan/benchmarks/physics/domain_adaptation.py

同一シナリオ・シードで各手法を比較し、逐次分析と観測窓全体の推定を
別集計にする。ドメイン適応では対象設備の初期観測数を揃え、観測前の
予測を評価する。各手法のハイパーパラメータは固定しており、
最適な調整後の性能順位を示す比較ではない。

## 9. 初期定量評価結果

2026-12-14 の CI run 49206706849、評価対象 revision
f05f707b6e7fb9432b3f4f84b0ce9d9fc7cc8d86 で、72件すべての評価を完走した。
シードは 0, 1, 2。状態推定は24時刻、EnKFと粒子フィルタは128粒子、
設備間適応は転移元16点、対象設備の初期1点と逐次評価12点を使用した。
結果は [CI Artifact](https://github.com/tanakakao/robotorchan/actions/runs/49206706849/artifacts/16715250963)
の raw.jsonl、summary.csv、paired.csv、revision.txt、requirements.txt に保存した。
Notebook 100 も同一CIの notebooks ジョブで実行完了した。

状態推定の平均RMSE（3シード）:

| 手法 | 線形 | 非線形 |
| --- | ---: | ---: |
| EKF | 0.1883 | 0.1794 |
| Cubature KF | 0.1883 | 0.1949 |
| UKF | 0.1883 | 0.1901 |
| EnKF | 0.1855 | 0.1879 |
| Particle Filter | 0.1896 | 0.1923 |
| Weak-constraint 4D-Var | 0.1504 | 0.1514 |

4D-Varは観測窓全体の情報を利用するため、逐次分析とは別区分で評価した。
線形モデルのEKF・Cubature KF・UKFの結果は一致した。
非線形モデルではEKFの平均RMSEが逐次手法中で最小だったが、
3シードの初期評価であり一般的な優位性を示すものではない。

設備間適応の平均RMSE（3シード）:

| 手法 | Aligned | Shifted | Opposite |
| --- | ---: | ---: | ---: |
| Physical only | 0.7822 | 0.8363 | 0.7822 |
| Target-only GP | 0.3619 | 0.4239 | 0.3861 |
| Pooled GP | 0.0803 | 0.3878 | 1.1490 |
| Shared-local GP | 0.2299 | 0.2985 | 0.5418 |

Shared-local GPは共通残差と設備固有残差のある条件で対象設備のみの
モデルより低い平均RMSEを示したが、残差が反転する条件では悪化した。
反転条件の95%潜在応答区間の被覆率はPooled GPで2.8%、Shared-local GPで88.9%、
Target-only GPで97.2%だった。共有成分を導入しても負の転移は残る。
固定ハイパーパラメータ・合成データ・少数シードの結果であり、
実設備の精度保証や統計的有意差の証明ではない。実行時間には初回実行時の
初期化コストが含まれるため、速度順位の断定にも使用しない。

再現にはリポジトリルートで次を実行する。

```bash
python benchmarks/surrogates/physics_assimilation.py --seeds 0,1,2 --n 24 --ensemble-size 128 --n-source 16 --n-target 12 --output physics-assimilation-output
```
