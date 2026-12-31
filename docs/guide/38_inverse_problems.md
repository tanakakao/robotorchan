# 38. 逆問題・ベイズ逆解析・SBI の実装ガイド

[理論と解析解](../theory/38_inverse_problems.md) ・ [環境の準備](../getting_started/installation.md) ・ [可視化](visualization.md)

測定値を手元に置き、どの入力ならその値を説明できるかを推定します。
たとえば、振動の観測から材料の剛性を推定する場合、剛性が未知量で、剛性から振動を計算する関数が順モデルです。
最初に、観測の密度を計算できるか、順モデルを何度呼べるかを確認します。

| 手元にあるもの | 入口 | 最初の確認 |
| --- | --- | --- |
| 既知の測定誤差と決定論的な順モデル | [114. 解析解、MAP、SMC](../../examples/notebooks/114_inverse_gaussian.ipynb) | 欠測を除いた順序、推定値の単位、局所感度 |
| 高価な順モデルの計算結果と追加の計算予算 | [115. GP による逆解析と計算点の選択](../../examples/notebooks/115_inverse_active.ipynb) | 予測分散の寄与、複数の解、追加評価の費用 |
| 測定を模擬できる確率的な順モデル | [116. 棄却 ABC と合成尤度](../../examples/notebooks/116_inverse_sbi.ipynb) | 受理数、許容幅、要約が失う情報 |
| 既存の物理モデルと構造誤差のカーネル | [97. Bayesian calibration](../../examples/notebooks/97_physics_calibration.ipynb) | 物理パラメータと残差の交絡、校正後の条件付き予測 |

以下の逆問題の名前は [robotorchan.inverse の公開 API](../../src/robotorchan/inverse/__init__.py) から読み込みます。
推論結果の表示は `robotorchan.visualization`、較正の既存手法は `robotorchan.physics` が担当します。

## 1. 観測とパラメータの形を合わせる

[問題の定義](../../src/robotorchan/inverse/problem.py)では `InverseProblem` に
`parameter_dim`、`observed`、`forward` を渡します。パラメータの次元を d、
全観測の要素数を n、欠測を除いた個数を m とします。

| 入出力 | 契約 |
| --- | --- |
| `theta` | 物理座標の浮動小数点テンソル `[..., d]`。先頭軸は独立に評価する候補 |
| `forward` | バッチをまとめて受け取る関数。出力の先頭軸、dtype、device を保つ |
| `observation_operator` | 任意の観測操作。適用後は `[..., *observed.shape]`。`LinearObservation` は最後の軸に固定行列を作用させる |
| `bounds` | 有限な上下限 `[2, d]`。境界を含む。事前分布の指定は別途必要 |
| `mask` | 観測と同じ形の bool。True が観測済み。NaN は欠測と明示した観測だけに使える |
| `problem.evaluate(theta)` | `InverseEvaluation` の `observed` は `[m]`、`predicted` と `residual` は `[..., m]`。残差は観測値から予測値を引いた値 |

全観測を平坦化した順序で `indices` が選ぶ位置を確認します。順モデルが欠測位置に返す値も有限である必要があります。
故障したシミュレーションをゼロに置き換えると、そこでゼロが得られたという別のデータになります。
[形状と失敗時のテスト](../../tests/inverse/test_inverse_problem.py)で許容される例を確認できます。

## 2. 尤度と推論座標を選ぶ

[事後分布の実装](../../src/robotorchan/inverse/posterior.py)の `InversePosterior` は
`problem`、`prior`、`noise` をキーワードで受け取ります。事前はイベント形状 `[d]` の同時分布です。
独立な正規分布を並べるときは `torch.distributions.Independent` で最後の軸をイベントにします。

- `noise` に共分散を渡す場合は、欠測を含む全測定の正定値行列 `[n, n]` が必要です。分散を対角に置きます。両軸に同じマスクが適用されます。
- 加法誤差の分布を渡す場合は、観測された順の `[m]` がイベントです。誤差の符号は `observed - predicted` です。
- 独立な中心ガウスの構造誤差は `discrepancy_covariance` に全測定の固定共分散を渡します。非ガウス誤差と追加のガウス不確かさを積分する場合は、正定値の追加共分散と `quadrature_order` が必要です。積型求積の点数は次元とともに急増します。

| 呼び方 | 入力と結果 |
| --- | --- |
| `target.log_likelihood(theta)` | 物理座標 `[..., d]` に対する観測の対数密度 `[...]`。事前分布の項は含まない |
| `target(z)` | 1 点 `[d]` に対する正規化前の対数事後密度。変換を指定したときは `theta = transform(z)` とし、対数ヤコビアンを一度加える |
| `target.prior.log_prob(grid) + target.log_likelihood(grid)` | 事前の台と物理境界内の格子で一括評価する式。確率質量に直すときは各点の代表体積を掛けて正規化する |

`target` を 2 次元の格子に直接適用すると形状エラーになります。変換後の密度を物理座標の MAP として解釈すると、座標変換だけで推定値が動きます。
[密度・支持域・変換のテスト](../../tests/inverse/test_inverse_posterior.py)を参照してください。

## 3. 点推定と標本を読む

| 手段 | 結果と診断 |
| --- | --- |
| [`fit_inverse_least_squares` と `fit_inverse_map`](../../src/robotorchan/inverse/optimization.py) | 物理座標の初期値 `[restarts, d]`。前者は残差二乗和の半分、後者は変換なしの負の対数標的を最小化。`InverseFit` の `estimate` は返された損失が最小の点。各開始点の `projected_gradient_norms`、評価数、有界なら停止報告も確認 |
| [`inverse_identifiability`](../../src/robotorchan/inverse/identifiability.py) | 1 点で応答平均のヤコビ行列を調べる。固定した観測共分散による白色化も可能。事前情報、共分散の微分、大域的な別解は含まない。縮約 SVD の右特異ベクトルは零空間全体を含むとは限らない |
| [`sample_inverse_smc`](../../src/robotorchan/inverse/smc.py) | CPU で事前から開始し、物理座標で尤度を温度調整。`TemperedSMCResult` の `particles` と最終 `weights` を対で使う。`stage_weights` と ESS は再標本化前。周辺尤度は推定しない |
| [`sample_inverse_pyro`](../../src/robotorchan/inverse/sampling.py) | `inverse-sampling` extra で HMC または NUTS。CPU 上で有限かつ微分可能な標的を使う。変換指定時は初期値も `PyroSamplingResult` の `samples` も変換前の座標。発散、受理率、ウォームアップも記録 |
| `inverse_chain_diagnostics` | 同じ extra で `[chain, draw, d]` を受け、`ChainDiagnostics` に順位正規化した分割 R-hat、中心部と裾の ESS を返す。定数の連鎖がある成分は R-hat が無限大、ESS が NaN |

[較正ガイド](physics_calibration.md)の `calibration_laplace`、`sample_calibration_mcmc`、`fit_calibration_variational` はスカラーの対数標的に再利用できます。
Laplace 近似では内部停留点と正定値の曲率を確認します。複数の初期値で別の峰に止まるときは、対角ガウス近似や 1 本の連鎖だけで結論を出さず、峰ごとの標本数も比較します。

## 4. GP で順モデルを置き換える

[`BoTorchForward`](../../src/robotorchan/inverse/surrogate.py) に学習済みの BoTorch モデルを渡します。
通常の呼び出しは潜在応答の平均を返します。`evaluate_surrogate` は同じ問い合わせから評価結果と観測順の潜在共分散を返します。
`input_map` はパラメータを `[..., q, p]` に写し、同時に予測したい q 点を区別します。
独立したパラメータ候補を q 点に並べると、不要な候補間共分散まで計算することになります。

`marginalize_surrogate=True` で潜在共分散を尤度に入れます。
測定雑音をモデル予測と `noise` の両方に加算しないようにします。
`max_covariance_bytes` はマスク適用前の密な共分散に対する上限で、処理全体のメモリを制限する機能ではありません。
ハイパーパラメータの推定誤差はこの操作だけでは伝播しません。

| 観測の種類 | 適用範囲 |
| --- | --- |
| 不規則な測定位置の曲線 | [`make_functional_inverse_posterior`](../../src/robotorchan/inverse/functional.py) は [FunctionalData](37_functional_gp.md) の 1 曲線・選択した 1 チャネルとスカラー座標 GP を使う。観測点の順で共分散を取り出す |
| 時系列の残差 | [`StateSpaceNoise`](../../src/robotorchan/inverse/dynamic.py) を `noise` に指定。初期分布の時刻は先頭行が欠測でも最初の時刻。状態を介した時間相関をイノベーションで扱う。密な追加共分散との同時積分には対応しない |
| 複数の忠実度 | `target_fidelities` で推定対象の忠実度を固定。物理パラメータから固定列を除く。追加の計算候補には実際の忠実度と費用がある |

[`make_inverse_variance_reduction`](../../src/robotorchan/inverse/active.py) は単一出力 GP に対し、固定した事後質量で重み付けした分散減少を評価します。
`quadrature_weights` には代表体積や提案分布の補正を渡します。事前と尤度は内部で掛けるため、事後質量を重ねて掛けないでください。
`simulator_variance` は追加計算の正の雑音分散です。候補を `robotorchan.optim.optimize_acqf` で選び、モデル更新後に獲得関数を再構築します。
異なる費用の候補を比べる場合は別途予算を管理します。

実測条件を選ぶ場合は[ベイズ実験計画](acquisition/09_active_learning.md)の情報利得を検討します。
実測値の追加には、線形ガウスなら [`GaussianInverseState`](../../src/robotorchan/inverse/sequential.py) の `update` が使えます。
誤差が相関する行は一緒に取り込み、更新間で独立な測定ブロックだけを逐次追加します。再開時は消費した測定 ID も保持します。
同じ場所で新たに測り直した値には新しい ID を与えます。

## 5. 尤度を使わない推論とニューラル SBI

[棄却 ABC と合成尤度](../../src/robotorchan/inverse/likelihood_free.py) では、入力の各行で独立な模擬観測を作ります。
測定誤差もシミュレーターに含め、観測と模擬値に同じ決定論的な要約を適用します。
棄却 ABC と合成尤度の seed が制御するのは CPU の PyTorch 乱数です。外部ソルバーなどの乱数は別に管理します。

- `sample_rejection_abc` は閾値以下の提案を受理します。`RejectionABCResult` の `samples` は等重みです。範囲外の提案も受理率の分母に含みます。実際に模擬した行数は `evaluations` で確認します。受理数ゼロも結果として記録します。
- `gaussian_synthetic_log_likelihood` は 1 点での反復要約から平均と不偏共分散を推定します。反復数は要約次元を超え、共分散が正定値である必要があります。`SyntheticLikelihoodResult` の `log_likelihood` は seed に依存する近似値です。通常の HMC の標的には使えません。
- [`fit_inverse_sbi`](../../src/robotorchan/inverse/neural.py) は `inverse-sbi` extra を使います。CPU の float32 で事前、観測、模擬値、既定 dtype を揃えます。`SNPE` は事後、`SNLE` は尤度、`SNRE` は密度比を学習します。事前予測からの 1 ラウンドに限定されます。境界を指定する場合は、区間の台が境界に収まる事前分布を使います。`SBIResult` の `posterior` は観測で条件付けたネイティブの事後分布です。

`outside_training_range` は要約各成分の範囲だけを調べます。すべて False でも同時分布の台に入る保証はありません。
`converged` は学習の停止条件に関する情報です。模擬真値の順位、保留データ、再現観測で推論の妥当性を別に確認します。
[学習と標本生成の例](../development/inverse-problems/architecture.md#neural-sbi-adapters)と[推定器別のテスト](../../tests/inverse/test_inverse_neural.py)で、事後を直接学習する場合と、学習後に MCMC が必要な場合の違いを確認できます。

## 6. 既存コードからの移行と再現

- **物理モデルの校正を続ける場合**　`GaussianCalibration` はそのまま使えます。残差カーネルのパラメータを同時推定したり、測定で条件付けた残差を新しい位置へ伝播したりする用途に適しています。[`make_physical_calibration`](../../src/robotorchan/inverse/physical.py) は `PhysicalParameter` の制約と独立な事前からこのオブジェクトを作ります。生の推論座標への変換補正は含まれています。
- **固定の構造誤差を移す場合**　物理モデルの設計点を固定し、パラメータを受け取る順モデルにします。独立な測定分散を対角行列へ、固定の構造誤差を `discrepancy_covariance` へ移します。既存の事前密度と座標を揃え、複数点の尤度と勾配を比較します。[移行テスト](../../tests/inverse/test_inverse_migration.py)では相関のある構造誤差と欠測を含めて解析解も検証しています。
- **不確かさを伝播する場合**　[UQ](34_uncertainty_quantification.md) の `propagate_uncertainty` に物理座標の標本と対応する重みを渡します。相関した事後標本に独立入力を仮定する [Sobol 指標](35_sensitivity_analysis.md) をそのまま適用すると解釈が変わります。
- **設定から実行する場合**　`list_components` と `describe_component` で `inverse_forward`、`inverse_problem`、`inverse_posterior`、`analysis` を確認します。`build_component` で組み立てた分析は、呼び出した時点で実行されます。任意の関数や学習済みモデルは信頼できる参照で渡します。`Study` の最適化試行とは別に管理します。[設定例](../development/inverse-problems/architecture.md#discovery-and-workflow)と[再実行テスト](../../tests/workflow/test_configuration_inverse.py)を参照してください。

再現には設定のダイジェストだけでなく、データ、参照オブジェクト、コードの版、依存関係、乱数 seed、dtype、座標系、初期値、評価回数を保存します。
[検証手順](../../benchmarks/README.md#逆問題の事後分布と-abc)では、試行ごとの指標と失敗、独立な順位実験、診断図を記録します。
観測の再現チェックでは受理判定で使った雑音を再利用せず、新しい雑音を生成します。
