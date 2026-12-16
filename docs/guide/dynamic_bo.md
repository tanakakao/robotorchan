# Dynamic BO 実装ガイド

[理論](../theory/dynamic_bo.md) / [Notebook 81](../../examples/notebooks/81_dynamic_bo.ipynb)

## 1. 入力と時刻の準備

以下は時間を第0列、連続操作を第1列とする最大化問題である。時間は全期間で共通の単位に変換する。各ラウンドで時間を再正規化すると半減期や時間長さ尺度の意味が変わるため避ける。

時間列を第0列、操作列を第1列に配置した初期観測8件を用いる。初期時刻は0から0.3、操作範囲は0から1、評価時刻は0.4、0.5、0.6、0.7とする。目的関数は移動する最適操作からの二乗距離の負値。具体的なデータ生成コードは Notebook 81 の冒頭を参照する。

## 2. 下層 API：モデル、獲得関数、候補提案

make_dynamic_gp に初期観測と decision_time、time_lengthscale を渡し、fit で学習する。eval に切り替えて make_dynamic_acquisition の method=ucb、beta=2.0 を指定する。optimize_acqf_at_time に decision_time=0.4、target_time=0.5、optimizer=sobol、raw_samples=64 を渡す。実行コードは Notebook 81 の第1節を参照する。

候補は全入力座標を含む。第0列は0.5に固定され、第1列のみ探索される。EI を使う場合は同時刻の reference_X または明示した best_f を指定する。q>1 では共同獲得関数を用いる。TS は select_dynamic_thompson_candidates で有限候補集合から選択する。

### GPの構成を自分で指定する場合

`make_dynamic_gp` は新規GPクラスではなく、到着済みの履歴を選び、
既存の SingleTaskGP / MixedSingleTaskGP を構築する入口である。
連続入力では `covar_module`、混合入力ではネイティブの
`cont_kernel_factory` を指定できる。既定の空間×OU共分散は維持し、
`time_lengthscale` はその既定共分散の初期値にのみ使用する。
混合モデルや明示した共分散の時間尺度はそのカーネル側で設定する。

構築関数を介さず、履歴選択と観測分散の変換を独立に使用することもできる。
既知の正の物理観測分散を持つ連続入力の例：

```python
from robotorchan.models import SingleTaskGP
from robotorchan.temporal.dynamic_history import select_dynamic_history
from robotorchan.temporal.online import weighted_observation_variance

history = select_dynamic_history(
    train_X[:, 0], decision_time=0.6, half_life=0.2
)
keep = history.weights >= 1e-6
rows = history.indices[keep]
if not len(rows):
    raise ValueError("No retained observations")
noise = weighted_observation_variance(train_Yvar[rows], history.weights[keep])
model = SingleTaskGP(
    train_X[rows], train_Y[rows], train_Yvar=noise, outcome_transform=None
)
model.fit()
```

この例では標準GPの共分散を使用しており、Dynamic GPの既定の
空間×OU共分散と同じとは限らない。必要なら `covar_module` を渡す。
未到着観測は `available_times` で除外する。
有効学習分散と将来の物理観測分散は区別する。

## 3. 逐次ループと遅延

run_dynamic_bo に初期観測、bounds、意思決定・評価時刻、目的関数コールバックを渡す。例えば available_times を評価時刻+0.15、method=ei、retention=window、window_size=12、q=2 とすると、遅延付きバッチ最適化になる。実行例は Notebook 81 の第3節を参照する。

candidates は (rounds, q, d)、outcomes は (rounds, q, 1) のテンソル。training_counts は各ラウンドでモデルに渡された観測数、actions は保持方針、drift_scores は CUSUM の診断値を表す。available_times は評価時刻以降でなければならない。コールバックはシミュレーション用であり、実機への非同期ジョブ投入は行わない。

## 4. API配置と設定の選び方

| API | 実装 |
|---|---|
| make_dynamic_gp | [dynamic.py](../../src/robotorchan/models/temporal/dynamic.py) |
| make_dynamic_acquisition | [dynamic.py](../../src/robotorchan/acquisition/dynamic.py) |
| optimize_acqf_at_time | [dynamic.py](../../src/robotorchan/optim/dynamic.py) |
| run_dynamic_bo / DynamicBOResult | [dynamic_loop.py](../../src/robotorchan/optim/dynamic_loop.py) |
| ForecastAwareAcquisition | [forecast.py](../../src/robotorchan/acquisition/forecast.py) |
| DynamicKnowledgeGradient | [dynamic_lookahead.py](../../src/robotorchan/acquisition/dynamic_lookahead.py) |
| dynamic_regret | [dynamic_metrics.py](../../src/robotorchan/temporal/dynamic_metrics.py) |

| 引数 | 意味・注意 |
|---|---|
| method | ucb / ei / ts / kg |
| retention | full / window / discount / restart / adaptive |
| window_size | 最新観測の件数。ラウンド数ではない |
| half_life | 時刻と同じ単位。小さいほど忘却が強い |
| restart_interval | ラウンド単位の再起動間隔 |
| noise_variance | 物理観測ノイズの分散。標準偏差ではない |
| time_lengthscale | 時間カーネルの初期長さ尺度 |
| num_candidates | 有限候補集合・探索予算 |
| fit_steps | GP fit の最大反復数 |
| maximize | False で最小化 |
| seed | 候補サンプリングとループの乱数 |

初めは full と window を比較し、急変時の追従性と安定性を確認する。discount は古いデータを削除しないため、計算量削減目的なら window を検討する。adaptive の閾値は正常時の残差を用いて調整する。

## 5. Mixed・入力制約・Trust Region

MixedVariableSpace と CandidateConstraints は既存の最適化契約を利用する。時間と context_indices は固定し、整数・カテゴリは離散候補から選択する。Trust Region の dim は連続操作次元だけを数える。

TuRBOState の dim=1、batch_size=2、length=0.4 を指定し、run_dynamic_bo の trust_region に渡す。戻り値の trust_region_lengths と trust_region_centers から領域の推移を確認できる。Notebook 81 の第3節に実行例と可視化がある。

領域の長さは正規化された探索範囲に対する比率。点間制約は Trust Region、TS、EI/KG の参照集合構築では未対応である。実行可能な有限候補が見つからない場合はエラーになるため、候補予算や制約の表現を確認する。

## 6. Forecast-aware BO

第2列を外生環境条件とする場合、context_indices=(2,) とし、contexts は (rounds, 1)、forecast_scenarios は (rounds, scenarios, 1)、forecast_weights は (rounds, scenarios) とする。各シナリオで同じ操作を評価し、重み付き効用を最大化する。method は ucb または ei。重みを省略すると等重み。探索時の入力制約は全予測シナリオに対して課す。未知の実現条件に対する実行可能性までは保証しない。

予測値を実測値で置き換えて事前の候補選択に使うと情報漏洩になる。予測ありの場合、探索時の固定座標には第1予測シナリオを使用し、候補確定後に contexts の実現値へ置換して評価する。Forecast EI は `make_forecast_logei` を使用し、全シナリオで実行可能な共通参照設計を各Contextへ置換した上で、シナリオ別の事後平均最良値を基準とする。q=1 は native LogEI、q>1 は native qLogEI を使用する。最小化にも対応する。カテゴリContextには `MixedVariableSpace` の許容値を指定し、カテゴリの平均値をContextとして使わない。低層APIでは参照集合の時刻・入力制約・カテゴリ妥当性を呼出側で保証する。実現値が予測集合外の場合もシミュレーションは評価を行うため、実現制約違反は評価側で記録すること。予測なしの場合は contexts が意思決定時点で既知であることを前提とする。予測シナリオ自体の生成は呼出側の責務であり、意思決定時点までの情報に限定する。

### 多目的・ロバスト・費用考慮との接続

| 構成 | API | 契約 |
| --- | --- | --- |
| 多目的 | `make_forecast_logehvi` | Context別予測Pareto集合、共通HV参照点、連続出力制約、全シナリオで共通の操作 |
| ロバスト | `TemporalRobustAcquisition` | 操作摂動に対する効用のリスク集約。log効用の最悪値は `log_worst_case=True` |
| 費用・遅延 | `TemporalCostAwareAcquisition` | 正の点別費用、非負の遅延、log効用には `log_utility=True` |

多目的獲得関数は固定時刻の `optimize_acqf_at_time` と組み合わせる。Contextの固定値には予測シナリオの有効な代表行を使い、入力制約は `forecast_candidate_constraints` で全シナリオに課す。参照設計もその制約を満たす必要がある。目的は最大化に統一し、出力制約は残差が0以下を実行可能とする。

Context別に変化する費用を評価する場合は、費用補正をForecastAwareAcquisitionの内側に置く。外側に置くと代表Contextの費用で除算する別の方策となる。操作摂動を使う場合はContext・時間・カテゴリ座標に摂動を加えず、全組合せの物理制約を呼出側で保証する。既存の予測Context制約だけでは摂動後の実行可能性を保証しない。低層APIの組合せであり、Dynamic BOループの多目的化、実費用台帳との接続、確率制約の保証はここでは扱わない。

### Contextual BO / AL の対応範囲

[Notebook 87](../../examples/notebooks/87_temporal_contextual_bo_al.ipynb) は予測Contextを持つ単目的BOと費用考慮型回帰ALの実行例である。以下はPhase 16のContextual統合で提供するAPIと検証範囲であり、全組合せの性能保証ではない。

| 対象 | 対応 | 検証・制限 |
| --- | --- | --- |
| 既知Context・将来の既知Context | 固定座標 | 時間・Context・操作を分離 |
| 未知の将来Context | 有限シナリオ期待効用 | 実現値は候補確定後に使用 |
| 単目的 UCB / EI | 逐次ループ | q=1/2、遅延、カテゴリContext。EIは有限参照集合のplug-in基準 |
| 多目的・連続出力制約 | 低層 qLogEHVI | シナリオ別Pareto参照、q=1/2、逐次多目的ループは別契約 |
| 入力制約 | 全予測シナリオ | include_nominal=False で固定Contextを代入し、カテゴリ操作座標に対する一般の線形制約の禁止を維持 |
| 操作摂動・費用・遅延 | 低層ラッパー | 効用のWorstCase・費用率。摂動後の物理制約は呼出側の責務 |
| 回帰AL | 逐次ループ | Conditional IVR、費用、q=1/2、遅延、カテゴリContext |
| 分類AL | 逐次ループ | 二値・多クラス・順序、entropy / EPIG、q=2の回帰テスト |
| Trust Region | 単一領域の既存ループ | 連続操作のみ領域制限。複数領域の動的更新は別途扱う |
| 確率制約 | 未対応 | 有限シナリオの全件制約はchance constraintとは異なる |
| 未知Contextの予約との共同情報量 | 未対応 | 評価済みPendingのみ条件付け。時刻をまたぐ結合分布は別契約 |
| Forecast TS / KG | 未対応 | 既知ContextのTS / KGとは区別 |
| 工程全体の性能評価 | 別工程 | 共通の情報集合・評価予算による比較が必要 |

予測確率0のシナリオは効用計算から除外するが、明示された全シナリオ制約には引き続き含める。これは確率分布の台と保守的な制約集合を別々に指定したものとして解釈する。獲得関数の構築時の参照入力の妥当性は確率0でも必要である。低層APIで予測シナリオを代表Contextとして固定する場合は include_nominal=False を使える。従来の include_nominal=True は予測集合と既知の名目条件を同時に制約する場合に用いる。

## 7. Dynamic KG

method="kg" とし、lookahead_times に将来判断時刻、lookahead_contexts にその外生条件を渡す。将来時刻は評価より後、かつ観測到着以降であることが必要。num_fantasies を増やすと計算量が増える。有限の将来参照集合に対する一段先の情報価値であり、将来の状態遷移を操作する MPC とは異なる。

## 8. 評価とトラブルシューティング

同時刻の真の最適値と比較する dynamic_regret を使用する。ノイズ付き観測値をそのまま oracle と比較しない。Tracking error は操作座標の距離で計算する。Notebook 81 では静的 GP と時変 GP、履歴保持方法を同じ初期データと評価予算で比較する。

- 時刻エラー：decision <= target <= availability を確認する。
- Mixed エラー：固定カテゴリが許容値集合に含まれるか確認する。
- 実行可能点なし：制約、固定条件、有限候補予算を確認する。
- 追従不足：時間尺度、半減期、window_size、観測遅延を確認する。
- 数値不安定：重複点、ノイズ分散、入力スケールを確認する。

獲得関数は専用サブモジュールから公開する。汎用 Acquisition Factory / Study との統合はこの API の利用に必須ではない。

## 9. 再現可能な性能比較

[Dynamic BO benchmark](../../src/robotorchan/benchmarks/dynamic_bo.py) の run_dynamic_benchmark は、periodic、drift、jump の合成目的関数を対象とする。static、full、window、discount、restart、adaptive、ei、ts、trust を比較する。全方式は同じ初期観測、評価時刻、評価回数、観測ノイズ乱数、候補数、fit 最大反復数を共有する。ただし静的モデルと時変モデルのカーネルや候補生成の次元は異なり、同一の候補集合や計算時間を保証しない。

| 設定 | 解釈 |
|---|---|
| delay | 評価から観測到着までの時間。静的 GP も未到着観測を除外する |
| speed | 周期周波数、ドリフト傾き、急変時刻を変える係数 |
| noise | 観測ノイズ標準偏差。モデルに渡す分散は0.01を下限とする |
| rounds | q=1 の評価回数 |
| seed | 初期操作、観測ノイズ、候補生成の乱数 |
| methods | 比較対象の部分集合 |

summarize_dynamic_benchmark は条件ごとに seed 間の平均と標本標準偏差を返す。n=1 の標準偏差は None とする。異なる条件を混ぜず、重複 seed を拒否する。Regret は同時刻の解析的 oracle（目的値0）と潜在真値との差であり、観測ノイズを直接加えない。Tracking error は操作座標の平均絶対距離。感度分析では他の設定を固定して一因子ずつ変更する。Notebook 81 の第8節は遅延の小規模な比較であり、十分な seed 数による統計的優位性の主張ではない。

## 10. 手法選択の仮説と検証

| 状況 | 比較候補 | 確認する診断 |
|---|---|---|
| 緩やかな変化 | full / discount | 時間尺度と追跡誤差 |
| 急変 | window / restart / adaptive | 変化後の regret、履歴不足 |
| 高い観測ノイズ | full / discount | 短い window による推定不安定性 |
| 局所的な操作変更 | trust | 領域長、再起動、中心の追跡 |
| 外生条件の予測が利用可能 | Forecast UCB / EI | シナリオ重み、実行可能性 |
| 将来判断に情報を活用 | KG | 観測到着、参照集合、計算予算 |

この表は理論的な選択仮説であり、測定済みの性能順位ではない。Forecast と KG は外生条件・将来判断の情報契約が異なるため、現在の9手法の比較に無条件で混ぜない。Notebook 81 の第6・7節では Mixed TS の実行可能性と Forecast/KG の獲得関数の形状を確認する。

## 11. 時間適応型 Transfer BO

[Notebook 85](../../examples/notebooks/85_temporal_transfer_bo.ipynb) では、二つの転移元装置と対象装置について、到着済みデータによる時系列 GP の学習、Prequential 予測、重み更新、固定時刻の共同バッチ候補提案を実行する。数理的背景は [Dynamic BO の理論](../theory/dynamic_bo.md) を参照する。

| API | 役割 |
|---|---|
| temporal_transfer_weights | 時間加重二乗誤差の Softmax 重み |
| temporal_rgpe_weights | 時間加重順位損失の Bootstrap 重み |
| make_temporal_taf | 目標時刻の参照集合を基準とする共同 TAF |
| make_temporal_rgpe | 学習済み GP のモーメントマッチングによる事後分布 |

各 API の実装は [temporal_transfer.py](../../src/robotorchan/optim/temporal_transfer.py) にある。

### 11.1 履歴と予測の準備

validation_X は評価入力、validation_Y は一列の実測結果、predictions は観測行とモデル列からなる二次元 Tensor とする。最後のモデル列はターゲットとする。予測は各評価結果が到着する前に保存し、当時利用できたソース・ターゲット履歴で生成する。available_times は対象の観測到着時刻であり、予測を生成した時刻ではない。重み推定 API は予測の生成時刻や学習履歴を自動検証しないため、呼び出し側が情報漏洩を防ぐ必要がある。

### 11.2 重みの設定

half_life は時間座標と同じ単位、temperature は目的変数の二乗単位である。min_target_weight はターゲットへの最低配分であり、1 とすればソースを使用しない。RGPE では n_bootstrap と seed を設定する。到着済み観測がなければエラーとなり、RGPE で順位情報がなければターゲット単独とする。順位評価の全ペア列挙は観測数に対して二次の記憶量を要するため、大規模履歴では検証集合の管理が必要である。

### 11.3 候補提案

TAF では target_time と同一時刻の実行可能な reference_X を指定する。ソース、ターゲットは事前に fit し、同じ入力座標と目的単位を使用する。RGPE では重み付き予測分布から通常の qLogEI 等を構築する。改善基準は同時刻の参照予測に基づく。いずれも optimize_acqf_at_time で時刻と既知環境条件を固定する。重みは一つの判断ラウンド内で固定し、次の観測到着後に再計算する。

### 11.4 制限と評価

TAF と RGPE の獲得値は同一尺度ではない。RGPE は混合分布の Gaussian 近似であり、厳密な混合分布や相関タスク GP ではない。時間軸アライメント、時間による順位交絡の補正、多段先読み、異時刻 Pending の共同改善は未対応である。負の転移抑制は保証ではない。ターゲット単独・固定重み・時間適応重みを共通予算で比較し、dynamic regret と予測誤差、実行時間を評価する。Notebook 85 は小規模合成例であり統計的な性能比較ではない。


## 12. 時間依存型組合せ BO / AL

数理的背景は[Dynamic BO 理論](../theory/dynamic_bo.md)の時間依存型組合せベイズ最適化を参照する。
静的な組合せ探索との違いは、評価時刻を操作変数から分離し、観測の到着時刻を学習条件にする点にある。

### 12.1 モデルと有限候補探索

入力を [time, bit1, bit2] の順に配置する例を示す。時刻を含む入力全体と、
操作のみの候補集合を区別する。モデルは到着済み観測で構築し、fit を明示的に呼ぶ。

モデル構築では make_temporal_binary_graph_gp に観測入力・応答・判断時刻・到着時刻を渡し、fit で学習する。MixedVariableSpace に二値操作次元を整数として登録し、make_dynamic_acquisition で共同獲得関数を構築する。optimize_temporal_discrete には操作のみの候補集合、全入力の bounds、判断時刻と目標時刻、到着済み・未到着の入力履歴、バッチサイズを指定する。実行可能な使用例は [Notebook 88](../../examples/notebooks/88_temporal_combinatorial_bo_al.ipynb) を参照する。

TemporalBinaryGraphGP は時間以外の全座標が二値であることを要求する。
一般のカテゴリ・整数・連続Contextを含むモデルには make_dynamic_gp の
cat_dims 等の構造を利用する。有限候補Optimizer自体はモデルの種類に依存しない。
候補の時刻は探索中に固定され、過去時刻の設計を再評価できる。
同じ評価時刻・同じ操作の候補はContextの違いにかかわらず除外する。
exclude_previous_times=True は全時刻で同じ操作の再提案を禁止する。
繰り返し測定の配分を行うAPIではない。

### 12.2 大規模離散空間

optimize_temporal_hamming は MixedVariableSpace の操作座標だけから部分空間を作り、
HammingLocalSearchStrategy を使用する。initial_points と trust_region_center は
操作のみの座標、制約と履歴は元の入力座標で与える。
複数の実行可能な初期点を指定する。除外済み候補しか初期点にない場合はエラーになる。
全列挙は順序付きq-batchを評価し、max_batches を超えるとエラーにする。
Hamming探索は q=1 のみで、局所最大を回避する保証はない。
metadata の evaluations と steps は探索量の診断に使える。

### 12.3 逐次実験と能動学習

run_temporal_al はモデル生成・学習、獲得関数生成、評価をコールバックで指定する。
BOでもALでも使用できる。discrete_designs に操作のみの候補集合を渡すと有限列挙、
hamming_restarts を渡すと q=1 のHamming探索となる。両者は排他的である。
学習コールバックには到着済みラベルのみ、獲得関数コールバックには
未到着の既知入力を渡す。forecast_scenarios 使用時は評価前の未知Contextを
Pending条件付けに渡さないが、操作と予約時刻で重複除外する。
window_size で学習履歴を制限しても、候補除外用の履歴は維持する。
このループは評価を提案時に模擬実行し、ラベルを到着まで非公開とする
オフラインシミュレーションである。実際の非同期ジョブ実行基盤ではない。

### 12.4 離散摂動と物理制約

TemporalBinaryRobustAcquisition の flip_masks は boolean の [S, p] テンソル、
TemporalCategoricalRobustAcquisition の levels と transitions は
操作次元をキーとする辞書である。遷移表は [S, K_j] の許容カテゴリコードを持つ。
例えば levels={1: tensor([0., 2., 5.])} に対し
transitions={1: tensor([[0., 2., 5.], [2., 0., 5.]])} は恒等変換と
カテゴリ0・2の交換を表す。各シナリオでq点に共通の変換を適用する。
時間や固定Contextの次元は摂動対象から除外する。

discrete_scenario_constraints に robust.scenario_inputs と bounds、q、
元の CandidateConstraints、必要に応じて variable_space を渡すと、
公称入力および全摂動入力の物理制約を検証する制約を生成できる。
有限列挙・Hamming探索向けの非微分制約であり、勾配ベースの最適化には使わない。
RiskMeasure の Expectation、WorstCase 等は獲得効用に適用する。
対数効用では log_worst_case=True と WorstCase を組み合わせる。
Contextによって費用が変化する場合、Forecastの内側で費用を補正する。
離散摂動とForecastを合成する場合は全組合せの物理制約も構成する必要がある。

### 12.5 対応範囲

| 機能 | 対応・検証範囲 |
| --- | --- |
| 二値グラフ×時間GP | 標準Exact GP学習、共同Posterior |
| 有限候補BO | q=1/2の回帰テスト、順序付き点間制約 |
| Hamming探索 | q=1、複数初期点、低層Trust Region |
| 逐次探索 | 遅延ラベル、移動窓、予約重複除外 |
| Forecast・多目的・出力制約・費用 | 有限列挙でqLogEHVIの低層合成を検証 |
| 回帰AL | 有限候補、Conditional IVR、費用、q=1/2 |
| 分類AL | 既存分類GP、entropy / EPIG、q=2 |
| 二値・カテゴリ摂動 | 共通シナリオの効用リスク、全シナリオ入力制約 |
| 一般カテゴリGraph GP | 未対応。既存Mixed GP等を利用 |
| q>1 Hamming共同探索 | 未対応 |
| 独立したバッチ内摂動・確率制約 | 未対応 |
| 実ジョブの非同期管理・Factory / Study | 別契約 |
| 性能比較 | 共通情報・予算の定量ベンチマークは後続工程 |

有限候補の全列挙でも確率的な獲得関数推定の誤差は残る。
性能優位性、動的regret上界、Hamming探索の大域最適性は保証しない。

## 13. 時間依存型混合変数 BO / AL

[Notebook 89](../../examples/notebooks/89_temporal_mixed_bo_al.ipynb) にモデル学習、共同BO、Alternating探索、遅延観測ALの実行例がある。

### 13.1 入力とモデルの選択

MixedVariableSpace の bounds は時刻・外生条件・忠実度を含む全入力座標で指定する。
integer_dims と categorical_values は元の入力座標を使う。
時間は連続次元に限定し、context_indices と重複させない。
make_dynamic_gp の cat_dims を指定すると既存のMixed GPを利用する。
この場合は時間も連続共分散の入力であり、time_lengthscale による分離型OU共分散を構築しない。
整数の距離はモデル内で連続的に扱われるが、候補の整数性は探索側で保証する。
到着時刻・履歴保持・fit は通常のDynamic GPと同じ契約である。

### 13.2 探索方法の選択

optimize_acqf_at_time の variable_space に混合空間を渡す。
BoTorch Mixed経路では optimizer_options の fixed_features_list に離散割当を指定する。
時間と既知Contextの固定値は別途合成されるため、矛盾する割当を渡さない。
BoTorch Mixedのq>1は逐次構成であり、Sobol・DE・GAの共同qバッチ評価とは区別する。
検証済みの探索方式は以下の表を参照する。

optimize_temporal_alternating は [temporal_mixed.py](../../src/robotorchan/optim/temporal_mixed.py)
から利用する。initial_points は操作だけでなく時刻と固定Contextを含む全入力の初期点集合。
q=1のみを対象とする。num_samples は各連続更新のSobol候補数、
max_steps は各初期点の最大反復数である。整数の1刻み近傍とカテゴリ遷移を評価し、
実行可能な厳密改善だけを採用する。SearchResult の metadata 内 utility_history で
各実行可能Restartの採用効用を確認できる。
初期点が固定条件に違反する場合はエラー、全初期点が制約違反の場合もエラーとなる。
等式制約下ではサンプル探索が改善できず初期点を保持することがある。

### 13.3 Multi-Fidelityと部分測定

make_temporal_decoupled_model の cat_dims と fidelity_dims を併用すると
各出力の到着済み履歴に基づくMixed Multi-Fidelity GPを構築する。
時間・カテゴリ・忠実度の座標は互いに重複させない。
忠実度は正規化された0から1の数値を用いる。
optimize_temporal_mixed_fidelity に variable_space、fidelity_levels、masks、
output_costsまたはscenario_cost、budgetを渡すことで、
固定時刻で候補別忠実度・出力マスクを選択できる。
目標時刻・目標忠実度の参照集合を獲得関数へ渡し、実測候補の忠実度とは区別する。
このOptimizerは予算の照会のみを行い、予約・精算は呼出側の責務である。

### 13.4 対応範囲と制約

| 機能 | 対応・検証範囲 |
| --- | --- |
| 回帰Mixed GP | 到着済み履歴、共同Posterior、標準fit |
| BoTorch Mixed | q=1/2、離散割当、q>1は逐次構成 |
| Sobol・DE・GA | q=1/2、共同候補、固定座標、入力制約 |
| Alternating | q=1、連続Sobolと離散近傍、複数Restart |
| Forecast・多目的・費用 | 低層qLogEHVIと全Context制約 |
| Robust BO | 連続摂動・カテゴリ遷移、指定シナリオの物理制約 |
| 回帰AL | Conditional IVR、q=1/2、遅延、履歴窓 |
| 分類AL | 二値・多クラス・順序、entropy / EPIG、q=2。カテゴリ専用分類カーネルの検証ではない |
| 固定Fidelity | Contextと区別した固定座標 |
| Mixed Multi-Fidelity・Decoupled | 出力別GP、EPIG、q=1/2、候補別忠実度・マスク・費用 |
| One-shot MFKG | 通常の時間固定探索・Alternatingでは非対応。専用拡張候補Optimizerが必要 |
| 連続混合空間での予約重複除外 | 自動保証なし。有限列挙とは異なる |
| その他のMixed backend・任意の合成 | この節の時間依存統合テストの対象外 |
| Factory・Study・定量比較 | 後続工程 |

通常の時間固定探索にOne-shot獲得関数を渡さない。
獲得関数ラッパー内にOne-shotを隠しても互換性は得られない。
カテゴリを連続摂動で変化させず、カテゴリ遷移を使う。
摂動・Forecastの全組合せに対する制約は利用者が構成する。
大域最適性、確率制約、実運用の非同期スケジューリングは保証しない。

## 14. Dynamic TuRBO-1 / 複数領域探索

[Notebook 90](../../examples/notebooks/90_dynamic_multi_region_bo.ipynb) にForecast対応の複数領域探索、遅延観測付き逐次ループ、領域中心・長さの可視化、Conditional IVRの実行例がある。

### 14.1 状態と逐次ループ

単一領域は既存の run_dynamic_bo に trust_region を指定する。
複数領域は [dynamic_multi.py](../../src/robotorchan/optim/trust_region/dynamic_multi.py)
の DynamicMultiRegionState に TuRBOState のタプルと restart_lengths を指定する。
dim は時間・Context・離散座標を除いた連続操作の次元数であり、全領域で共通とする。
batch_size は領域別に指定できる。
run_dynamic_multi_region は [dynamic_multi_loop.py](../../src/robotorchan/optim/trust_region/dynamic_multi_loop.py)
から利用する。初期観測と到着時刻、判断時刻、評価時刻、評価関数を指定する。
初期状態には予約済み提案を含めない。

結果の candidates と outcomes は領域別バッチサイズに対応するテンソルのタプル。
region_indices、region_lengths、region_centers、region_generations、
reference_values は各判断ラウンドの診断である。
training_counts、drift_scores、retention_actions で学習履歴と適応保持を確認する。
final_state は最終判断時刻時点の状態であり、それ以降の未到着予約を保持する。
実運用の非同期スケジューラや再開可能なジョブ管理機構ではない。

### 14.2 候補探索とForecast

propose_dynamic_multi_region は [dynamic_multi_search.py](../../src/robotorchan/optim/trust_region/dynamic_multi_search.py)
にある。学習済みの単一出力モデル、状態、全入力bounds、判断時刻、評価時刻を渡す。
previous_centers と previous_generations は直前の提案時の中心と世代を対で指定する。
excluded_X は同一時刻・同一操作の除外履歴であり、Contextの相違は重複判定に含めない。
num_candidates は各候補プールのサンプル数で、領域数とは別の予算である。

既知Contextは context_indices と context で固定する。
予測Contextでは forecast_scenarios と forecast_weights を指定し、
低層APIの context には第1シナリオを渡す。
逐次ループでは contexts に実現値、forecast_scenarios に各ラウンドの予測値を渡す。
候補確定前に実現値を探索に使用しない。
全予測シナリオの点別制約を満たす候補のみを選ぶ。
実現値が予測集合外なら制約違反を評価側で記録する。

### 14.3 汎用獲得関数経路

低層APIの acquisition_factory は領域番号とバッチサイズから
獲得関数を返すコールバックである。省略すると共同Thompson Samplingとなる。
指定時は各領域で共同バッチをサンプルし、獲得値が最大のバッチを選ぶ。
返却値の sampled_score はこの経路では獲得関数値を表す。
領域中心は引き続き単一出力モデルの対象時刻事後平均で計算する。
Forecastと汎用獲得関数を併用する際は、獲得関数側でシナリオ集約を行う。
異なる領域の効用尺度を揃え、対数値と線形値を混ぜない。
Robustラッパー使用時の摂動後制約は呼出側で構成する。
直接One-shot獲得関数を渡すことはできない。
汎用経路は低層探索のみで、逐次ループの領域更新は目的値改善に基づく。

### 14.4 対応マトリクス

| 対象 | 対応範囲 |
| --- | --- |
| 単一領域 | 既存Dynamic BOループ |
| 複数領域 | 共通GP、領域別状態・再起動、バッチ単位配分 |
| 遅延観測 | 到着順・世代別更新、予約IDの二重処理防止 |
| 履歴保持 | 件数、経過時間、既知観測分散の時間割引 |
| ドリフト | 領域別CUSUM、適応保持、任意の領域再起動 |
| Mixed・既知Context | 連続操作のみ領域縮小、離散座標を全域維持 |
| Forecast TS | 共同サンプル、シナリオ加重、全シナリオ制約 |
| 汎用共同獲得関数 | 低層コールバック、有限バッチサンプリング |
| 回帰AL | Conditional IVRの低層接続、Pending条件付け |
| Robust・費用考慮 | LogEI系の低層合成、摂動制約は利用者の責務 |
| One-shot KG / MFKG | 非対応 |
| 多目的・分類・部分観測専用の領域更新 | 未対応 |
| 点間制約・確率制約 | 未対応 |
| 原著TuRBO-mの独立局所GP・点単位配分 | 本方式とは異なる |
| 実ジョブ管理・Factory / Study・定量性能比較 | 後続工程 |

領域長の更新は観測目的値と同時刻比較基準に基づく。
回帰ALの低層候補選択ができることは、AL専用の状態更新則を
実装したことを意味しない。
共通GP方式には独立局所GPによる計算量削減の保証はなく、
性能優位性や動的regret上界も主張しない。

## 15. 時間依存機能の横断的互換性

### 15.1 共通契約

判断時刻は利用可能な情報を決める。評価時刻はモデルの時間入力であり、
観測到着時刻は学習に利用できる時刻である。期限は意思決定に寄与する
観測を選別する。これらの時計は交換できない。
時間は連続入力とし、Context・忠実度・操作変数と区別する。
run_temporal_al は全ラウンドの評価時刻・実現Contextを開始前に検証する。
Forecastの実現Contextは候補選択の効用計算に渡さない。

候補別と出力別の忠実度探索はいずれも context_indices、context、
variable_space に対応する。出力別忠実度では共有物理設計の忠実度列は
プレースホルダであり、選択出力の実忠実度を展開した入力で情報量・費用・
点別制約を評価する。可変行数への点間制約の写像は未対応。

支払マスクは期限内到着マスクとは別に保持する。
期限後の測定には情報価値を付与しないが費用は発生する。
費用シナリオは期待費用で順位付けし、予約費用で残予算を判定する。
探索は予算を変更せず、呼出側が予約・精算する。
同じ保留予約の二重精算は拒否されるが、IDの永久一意性や並行排他制御は提供しない。

### 15.2 検証済みの組み合わせと境界

次表は具体的な接続経路に対する回帰テストの範囲であり、
すべてのモデルと獲得関数の直積を保証するものではない。
Nativeは既存BoTorchまたはrobotorchanのモデル・獲得関数を利用する経路、
Compositionは明示的なラッパーや制約合成、Approximationは有限候補や
プラグイン参照による近似を意味する。

| 組み合わせ | 経路・検証範囲 | 境界 |
| --- | --- | --- |
| Contextual / Mixed BO | Native GP、固定時刻探索、q=1/2 | 時間・Contextを最適化しない |
| 有限候補 / Hamming AL | Native取得値、有限列挙または局所探索 | Hammingはq=1 |
| Forecast・有限候補AL・遅延 | Composition、同時刻予約除外 | 未確定ContextはPendingに渡さない |
| 多目的・出力制約・Forecast | Native qLogEHVI + Composition | 同時刻プラグインPareto参照 |
| Forecast・Safe BO | 全シナリオ事後信頼限界、q=1/2 | 確率的安全保証ではない |
| Robust・Forecast・多目的・Safe | Composition、連続摂動と全環境制約 | 獲得効用のWorst-caseであり結果分布のリスクではない |
| 二値・カテゴリRobust | Native離散入力とシナリオ変換 | 連続摂動による離散コード変更は禁止 |
| 候補別忠実度・Mixed・Context・部分測定 | 有限割当、共同候補、q=1/2 | One-shot補助変数は非対応 |
| 出力別忠実度・Mixed・Context・シナリオ費用 | 展開入力、有限割当、予約費用、q=1/2 | 点間制約は非対応 |
| Deadline・部分測定・費用 | 期限内情報量と支払マスクを分離 | 決定論的到着時計 |
| 回帰・二値・多クラス・順序の混在AL | 独立モデル、重み付き条件付き情報量、q=1/2 | 異種出力間の相関は学習しない |
| 異種出力・出力別忠実度・Deadline | 条件付き情報量またはParticle KG、q=1/2 | 分類は数値入力の時間・忠実度カーネル |
| Dynamic複数領域・Mixed・Forecast | 共通GPと共同TS、有限局所探索 | 原著TuRBO-mの独立GP配分とは異なる |
| Dynamic複数領域・AL・Robust・費用 | 低層の共同獲得関数経路 | AL専用領域更新は未対応 |
| One-shot KG / MFKG | 通常の時間固定・有限・Hamming・Alternating・領域・忠実度探索では非対応 | 有限参照KGとは別契約 |
| 実運用のジョブ管理・永続予約・並行処理 | 未対応 | シミュレーションおよび低層API |
| Factory / Studyとの統一 | 後続工程 | 本節は低層APIの検証範囲 |

任意のラッパーの内部に隠されたOne-shot獲得関数の自動検出は保証しない。
分類入力にカテゴリ専用カーネルが使われることと、分類獲得関数を
混合探索空間で最適化できることは別の能力である。
性能優位性、動的regret上界、未知の摂動・環境に対する安全性は主張しない。
