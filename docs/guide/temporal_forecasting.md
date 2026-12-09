# 時系列予測の実装ガイド

対応する[理論](../theory/temporal_forecasting.md)と[Notebook 79](../../examples/notebooks/79_temporal_forecasting.ipynb)を併読する。ここではモデルの学習から確率的予測、検証までの責務と入力・出力契約を整理する。

## 1. モデルと予測方法の選択

| 目的 | 推奨構成 | 注意点 |
| --- | --- | --- |
| 既知の時刻・操作条件から将来の軌跡を予測 | 時間カーネル付きGP + joint_forecast | 未来入力が既知であること |
| 固定ホライズンごとの高精度予測 | GP-NARX + direct_forecast | 教師の全ホライズンが学習起点までに利用可能であること |
| 可変ホライズン・状態依存の遷移 | 一段階GP + recursive_forecast | 遷移モデルの外挿・累積誤差 |
| 未来の環境条件が不確実 | scenario_forecast / recursive_scenario_forecast | シナリオの重みと時間依存 |
| 多変量の相関 | LMC・相関付きGaussian posterior | 共分散配置を確認 |
| 大量の履歴・逐次更新 | StateSpaceMaternGP・SVGP・StreamingVariationalGP + joint_forecast | モデル自体の近似・適用条件 |

予測関数は学習済みモデルを受け取る。新たなモデルレジストリや学習ラッパーを必要としない。既存の fit と posterior を使用する。推論のみなら eval と torch.no_grad を利用して不要な自動微分グラフを作らない。予測関数は学習データを追加したりハイパーパラメータを最適化したりしない。

## 2. 公開APIとモジュール

| API | 実装 | 責務 |
| --- | --- | --- |
| ForecastResult / joint_forecast / direct_forecast / scenario_forecast | [forecast.py](../../src/robotorchan/temporal/forecast.py) | モーメント、同時サンプル、形状変換、混合予測 |
| recursive_forecast | [recursive_forecast.py](../../src/robotorchan/temporal/recursive_forecast.py) | ラグ構築、条件付きGaussian軌跡、分解再利用 |
| recursive_scenario_forecast | [forecast_scenarios.py](../../src/robotorchan/temporal/forecast_scenarios.py) | 完全な未来共変量経路の抽選 |
| ForecastMetrics / evaluate_forecast | [forecast_metrics.py](../../src/robotorchan/temporal/forecast_metrics.py) | 周辺・軌跡の評価 |
| RollingForecastResult / rolling_forecast_backtest | [forecast_validation.py](../../src/robotorchan/temporal/forecast_validation.py) | 利用可能時刻を考慮した評価 |
| run_forecast_benchmark | [temporal_forecast.py](../../src/robotorchan/benchmarks/temporal_forecast.py) | 共通起点での手法比較 |

最初の5行の機能は robotorchan.temporal から直接 import できる。比較基盤は robotorchan.benchmarks.temporal_forecast に置く。

共通Workflowからは `robotorchan.workflow.forecast` と `backtest_forecast` を利用できる。既存の予測関数を選択する入口であり、別のモデル学習器や結果型を導入しない。Factory構築と起点ごとの学習を組み合わせる場合は[Capability-aware workflow](../capability_workflow.md)のForecast workflowを参照する。

## 3. Tensorと時刻の契約

モデル入力は浮動小数点Tensorとし、学習済みモデルのdtype・device・特徴量順序に揃える。通常は倍精度を推奨する。未来の時刻の正規化には学習時と同じ変換を適用する。

| 関数 | 入力 | 平均・分散 |
| --- | --- | --- |
| joint_forecast | (..., H, d) | (..., H, m) |
| direct_forecast | (..., O, d) | (..., O, H, m) |
| recursive_forecast | history (N, m) | (H, m) |
| scenario_forecast | (S, H, d) | (H, m) |
| recursive_scenario_forecast | history (N, m), scenarios (S, H, p) | (H, m) |
| evaluate_forecast | targets (O, H, m) | 各指標 (H, m) |

O は起点数、H は予測ステップ数、m は応答数、S はシナリオ数、p は外生特徴量数。ForecastResult.samples は先頭にサンプル数 B の軸を追加する。quantiles は指定確率の順に周辺分位点を返す。予測時刻を自動で記録する結果型ではないため、呼び出し側で時刻との対応を保持する。

observation_noise はモデルの posterior 契約に従う。joint / direct / scenario では Tensor の指定も可能だが、モデルがその形式をサポートする必要がある。再帰予測では bool を使う。固定ノイズを用いるモデルでは将来ノイズの扱いをモデルの仕様で確認する。

## 4. DirectとJointの違い

autoregressive_rows による学習行は、ラグ優先の入力とホライズン優先の教師を返す。直接予測には horizons と channels を実際の学習出力に合わせて渡す。複数起点の予測結果は起点軸を保つ。起点ごとに再学習する評価では個別に予測し、起点軸を積み重ねる。

Joint予測では、同一のposterior呼び出しに全時刻を含めることで時刻間依存を保持する。各時刻ごとにposteriorを呼んで周辺分布を連結することとは異なる。MultiOutputStateSpaceMaternGPやLongFormatMultiOutputGPのような相関付きGaussianモデルなら出力相関も利用できる。独立ModelListから出力相関を復元する処理は行わない。

## 5. 再帰予測

historyは時刻順に並んだ有限値の応答行で、最終行が起点となる。response_lagsはゼロを現在行とする観測ステップのラグであり、学習時の順序と一致させる。各ラグに対して全応答を並べ、その後にfuture_featuresの各行を連結する。

future_featuresの第k行は第k回の遷移の意思決定時点に対応する特徴量である。ターゲット時刻における外生変数を使用する設計なら、その変数が起点で既知かシナリオとして供給されたものである必要がある。複数の外生ラグは事前に同じ順序で構築する。カテゴリ変数は学習済みMixedモデルの符号化と一致させる。

num_samples=0は平均代入、正の整数は軌跡サンプリング。後者は各経路内の過去サンプルに条件付ける。点推定値だけの予測は不要なサンプル計算を回避できるが、再帰入力の不確実性を無視する。num_samples=1の標本分散はゼロとなるため、分布評価には十分なサンプル数が必要。

history_timesとtarget_timesを同時に渡すと経過時間ラグとなる。両時刻はhistoryのdtype/deviceに一致させ、厳密な昇順とする。max_ageは指定ラグからの最大追加経過時間である。履歴が不足する場合は例外とする。欠損のある履歴をそのまま再帰関数に渡せないため、学習起点で利用可能なデータだけで補完・履歴選択を行う。観測間隔の変化が遷移に影響する場合は経過時間を外生特徴量へ明示的に含める。

## 6. 共分散と長期予測

相関付きGaussian posteriorはモデルの共分散の配列順序に従い covariance_layout を指定する。LongFormatMultiOutputGP は point_major。output_major の分布は変換される。PosteriorList は各スカラーGaussian memberの独立共分散を組み立てる。非Gaussian posteriorや複雑なバッチ構造を暗黙にGaussianへ変換することはしない。固定された同一GPの整合的な有限次元分布が前提であり、入力集合によって過去の共分散が変わる近似推論には注意する。

ブロックCholesky更新で過去の分解を再利用し、対称化とスケール依存の正則化を行う。大きな負の固有値はエラーとする。sample_batch_sizeにより同時処理する経路数を制限する。全サンプルは保存する。バッチサイズの変更は乱数消費順を変えるため、同じseedでも各サンプルが一致することを保証しない。比較にはモーメント・共分散・評価スコアを用いる。

## 7. 未来環境のシナリオ

scenario_forecastは各シナリオについて同時事後分布を評価し、全分散の法則で周辺モーメントを求める。recursive_scenario_forecastはシナリオを一度抽選して経路全体を固定し、内部で再帰サンプリングする。後者の平均・分散はMonte Carlo推定である。

weightsは非負の有限Tensorで合計が正。省略時は等重み。シナリオの選択とGPの不確実性は別の情報源である。環境シナリオの確率が不正確なら、予測モデルが正しくても全体の校正は保証されない。実現した未来共変量を評価時に入力してよいのは予測起点でその情報が利用可能だった場合に限る。

## 8. 評価・Rolling-origin

evaluate_forecastは(起点,ホライズン,出力)の形状で評価する。単一起点の結果は起点軸を追加する。サンプルが存在すれば経験分布の分位点、CRPS、Energy Scoreを計算し、存在しなければガウス近似の区間・CRPSを計算する。Gaussian NLPDは常にモーメントに基づく診断値である。

NaN教師はホライズン・出力単位で除外し、countがゼロならその周辺指標はNaN。Energy Scoreは教師が完全な起点のみを対象とする。軌跡の単位・長さが異なるとスコアの比較は適切でない。サンプル同士の距離計算はブロック化されるが、演算量はサンプル数の二乗に比例する。

rolling_forecast_backtestのpredictorには履歴時刻、利用可能な履歴応答、未来の予定時刻だけを渡す。遅延ラベルはNaNへマスクし時刻軸を保持する。predictorの内部でモデル生成、fit、前処理、予測を行う。外部変数や学習済みモデルをクロージャに持たせる場合の情報漏洩までは自動検出しない。起点は昇順の観測行番号であり、評価対象はその後の観測ステップ数である。経過時間のホライズンに対する任意のターゲット対応は別途 elapsed_autoregressive_rows 等を利用して構成する。

## 9. Benchmarkの解釈

比較スクリプトは[benchmarks/temporal/temporal_forecast.py](../../benchmarks/temporal/temporal_forecast.py)。Persistence・Direct・Recursive Mean・Recursive Pathwise・Jointを同じ合成系列と起点で比較する。各起点で新しいモデルをfitする。Recursive MeanはGaussian周辺診断であり、軌跡スコアは定義しない。Persistenceは決定論的であるためGaussian NLPDは報告しない。Jointは物理時刻、ラグモデルは観測ステップを入力とするので、不規則系列では表現の違いも比較に含まれる。

複数seed、学習データ量、ホライズン、サンプル数を変え、性能の分布を確認する。合成系列での結果を実設備での優位性と同一視しない。学習時間と予測時間を分離し、推論バッチ数を変えた性能比較では同一モデル・同一ホライズン・同一総サンプル数を用いる。

[固定キャンペーンの評価レポート](../../benchmarks/temporal/results/2026-12-08/README.md)では、実データのChronological split、Persistence・Seasonal Naive・AR・SARIMAX・GPの比較と、計算時間・校正の限界を確認できる。[実データNotebook一覧](../../examples/notebooks/case_studies/README.md)には電力・大気質・欠損補間・多変量予測・NARXなどの例がある。欠損補間のsmoothingは将来予測と異なり、欠損時刻より後の観測を使用し得るため同じ評価条件とみなさない。

## 10. トラブルシューティングと適用範囲

| 症状 | 確認事項 |
| --- | --- |
| 予測出力形状が合わない | ラグ順序、モデル出力数、ホライズン優先の教師配置 |
| 経過時間ラグが取得できない | 時刻の単位、履歴の長さ、max_age |
| 共分散のPSDエラー | dtype、入力尺度、モデルの共分散配置、近似の整合性 |
| 長期予測の計算負荷 | sample_batch_size、ホライズン、出力数、GP自体の計算費用 |
| 過度に狭い予測区間 | 潜在と観測の区別、平均代入による入力不確実性の欠落 |
| 評価が不自然に良い | 遅延ラベル、前処理、未来外生変数の情報漏洩 |

確率分類・順序分類の時間依存予測は回帰Gaussian軌跡と異なる。モデルのposteriorを利用した回帰予測の説明をそのまま分類に適用しない。動的BO・Temporal ALは予測を基盤にした別の意思決定機能である。

実行例、グラフ、比較指標の計算は[Notebook 79](../../examples/notebooks/79_temporal_forecasting.ipynb)にまとめている。
