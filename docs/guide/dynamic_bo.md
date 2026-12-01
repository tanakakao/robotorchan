# Dynamic BO 実装ガイド

[理論](../theory/dynamic_bo.md) / [Notebook 81](../../examples/notebooks/81_dynamic_bo.ipynb)

## 1. 入力と時刻の準備

以下は時間を第0列、連続操作を第1列とする最大化問題である。時間は全期間で共通の単位に変換する。各ラウンドで時間を再正規化すると半減期や時間長さ尺度の意味が変わるため避ける。

時間列を第0列、操作列を第1列に配置した初期観測8件を用いる。初期時刻は0から0.3、操作範囲は0から1、評価時刻は0.4、0.5、0.6、0.7とする。目的関数は移動する最適操作からの二乗距離の負値。具体的なデータ生成コードは Notebook 81 の冒頭を参照する。

## 2. 下層 API：モデル、獲得関数、候補提案

make_dynamic_gp に初期観測と decision_time、time_lengthscale を渡し、fit で学習する。eval に切り替えて make_dynamic_acquisition の method=ucb、beta=2.0 を指定する。optimize_acqf_at_time に decision_time=0.4、target_time=0.5、optimizer=sobol、raw_samples=64 を渡す。実行コードは Notebook 81 の第1節を参照する。

候補は全入力座標を含む。第0列は0.5に固定され、第1列のみ探索される。EI を使う場合は同時刻の reference_X または明示した best_f を指定する。q>1 では共同獲得関数を用いる。TS は select_dynamic_thompson_candidates で有限候補集合から選択する。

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

第2列を外生環境条件とする場合、context_indices=(2,) とし、contexts は (rounds, 1)、forecast_scenarios は (rounds, scenarios, 1)、forecast_weights は (rounds, scenarios) とする。各シナリオで同じ操作を評価し、重み付き効用を最大化する。method は ucb または ei。重みを省略すると等重み。実評価条件と全シナリオの入力制約を満たす必要がある。

予測値を実測値で置き換えて事後的に評価すると情報漏洩になる。シミュレーションでは contexts を既知の実評価入力として渡すため、未知の実現値を完全に隠した運用シミュレータではない。Forecast EI は実評価条件で構成した共通基準を使用する。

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
