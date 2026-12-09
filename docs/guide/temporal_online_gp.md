# オンラインGP・忘却・適応的再学習 実装ガイド

[理論](../theory/temporal_online_gp.md) ｜ [Notebook 78](../../examples/notebooks/78_online_temporal_gp.ipynb)

## 1. モデル選択と設計の境界

オンライン化は、新しい観測が到着するたびに予測モデルを更新することである。学習データの保持、カーネルの再学習、古い情報の忘却、観測の取得を分けて考える。

| 要件 | 推奨API | 更新後の性質 |
| --- | --- | --- |
| 固定パラメータの正確なGP条件付け | condition_temporal_gp | 元モデルを残して新モデルを返す |
| Matérn時系列・不規則間隔・欠損 | StateSpaceMaternGP.append_observations | モデルを更新、終端状態を再利用 |
| 直近観測を選択 | temporal_window_indices | ソート済みの元行index |
| 固定ノイズの時間忘却 | make_temporal_weighted_gp | 重み付きExact GPを構築 |
| SVGPの再学習 | continue_temporal_svgp | ReplayデータのELBOを再最適化 |
| SVGPの重み付き学習 | fit_temporal_weighted_svgp | 重み付きELBOで学習 |
| 履歴を保持しない逐次更新 | StreamingVariationalGP | 固定誘導点・固定カーネル |
| 不規則間隔での忘却 | append_elapsed_observations | 経過時間による情報減衰 |
| 出力別の部分観測 | update_multioutput_streaming_gp | 独立ModelListの非破壊更新 |
| ドリフトに応じた選択 | adaptive_streaming_update | 更新・忘却・再学習を実行 |
| 出力別ドリフト | adaptive_multioutput_streaming_update | 独立出力ごとの選択と更新 |

使用例はNotebookに集約する。各APIの引数・返り値の正本はソースとdocstringである。

## 2. 共通データ契約

- 入力Xは原則(n,d)、回帰Yは(n,m)、既知ノイズYvarはYと同じ形状。時刻列はtime_dimで指定し、カテゴリ列と兼用しない。
- 時刻・半減期・時間幅は同じ単位を使用する。秒、日、正規化した時刻などを混ぜない。大きな絶対Unix時刻では原点を引くと数値条件が改善することがある。
- dtype/deviceをモデルと揃える。倍精度を基本とし、float32では誘導共分散の条件数やjitterに注意する。
- NaNは対応APIのみで未観測を表す。Exact GP、scalar Streaming、scalar Replayでは有限の有効観測に限定する。State-spaceでは欠損観測をスキップする。
- 未到着データ、重複イベント、再送、利用可能時刻の管理は利用者の責務である。更新APIが自動的に永続的な観測IDを管理するわけではない。
- Xの時刻とラベルが利用できる時刻の区別、固定時刻でのBOと時間そのものを選択するBOの区別を維持する。

## 3. 低層のウィンドウと忘却API

| API | 主な引数 | 出力・注意 |
| --- | --- | --- |
| temporal_window_indices | times, as_of, max_count, max_age | 過去のみを安定ソートし、最新件数・時間幅を併用 |
| temporal_forgetting_weights | times, as_of, half_life | 各観測の重み、未来は0 |
| predictive_residuals | Y, mean, variance | 標準化残差、周辺NLPD |

時刻列が未ソートでもウィンドウ選択は元データのindexを返す。同じindexでX、Y、Yvarを選択する。半減期が短いと適応性が高まる一方で情報が失われる。時刻のスケールを変更した場合はhalf_lifeやmax_ageも同じ比率で変更する。

## 4. Exact GPとState-space GP

[Exact条件付け実装](../../src/robotorchan/models/temporal/online.py) はBoTorchのcondition_on_observationsを利用する。対象は標準SingleTaskGP、MixedSingleTaskGPである。学習済みモデルをevalにし、既知ノイズと学習ノイズの指定を混在させない。元モデルは変更されない。raw_train_Xなどの生データスナップショットは初期構築時の由来情報であり、逐次追加後の全履歴を表すとは限らない。再学習には利用者が保持した履歴を使用する。

[State-space実装](../../src/robotorchan/models/temporal/state_space.py) は時刻が1列のMatérn状態空間GPを扱う。学習後にevalとパラメータ固定を行う。append_observationsでは以前の最終時刻より厳密に後の時刻が必要である。既知ノイズモードは維持する。履歴平滑化用データも保持するため、モデル全体の記憶量は履歴に依存する。固定パラメータによる未来予測と再学習を混同しない。

低層の[kalman_filter](../../src/robotorchan/temporal/kalman.py)はinitial_stateに前回の最終時刻・平均・共分散を渡せる。retain_history=Falseは今回の終端状態のみを返す。返される対数尤度は今回の観測分であり、累積尤度が必要なら利用者側で加算する。

## 5. Weighted Exact GPとReplay SVGP

[Weighted Exact](../../src/robotorchan/models/temporal/weighted.py)は固定の物理観測分散を重みで除して実効分散とし、標準またはMixed Exact GPを構築する。as_of、half_life、time_dim、max_count、max_age、min_weightで保持対象を指定する。必要なら構築後にfitする。raw_train_Yvarは実効分散であり、未来予測時の物理的観測分散とは異なる。outcome_transformは使用しない。

Replayのcontinue_temporal_svgpには新規バッチだけでなく次の学習で使用する保持データ全体を与える。誘導点とパラメータを初期値として引き継ぎ、通常ELBOを再最適化する。学習可能なパラメータが必要である。

[Weighted SVGP](../../src/robotorchan/models/temporal/weighted_variational.py)は同じReplay契約で、as_of、half_life、時間窓、min_weightを使用する。epochs、lr、batch_sizeを指定できる。WeightedVariationalELBOはGPyTorchのELBOを基礎とし、重みの総和で正規化しない。scalar・変換なしが現在の対応範囲である。通常のfitを再び実行すれば重み付き目的を維持するとは限らない。

Mixed SVGPではカテゴリ列を明示し、誘導点のカテゴリを連続値として学習しないよう固定する。独立多出力の場合は各出力のモデルを別々に学習する。

## 6. StreamingVariationalGP

[Streaming実装](../../src/robotorchan/models/temporal/streaming.py)は学習済みscalar Gaussian SVGPの誘導点事後分布を自然パラメータに変換する。元モデルはevalで、入力・出力変換なし、GaussianLikelihood、非バッチ誘導点が必要である。

| 操作 | 契約 |
| --- | --- |
| 初期化 | 学習済みSVGPから圧縮状態を構築 |
| append_observations | 新規X,Yのみ、in-place更新 |
| forgetting | 0〜1、旧尤度情報に適用 |
| weights | 新規行ごとの0〜1の重み |
| Yvar | 新規観測の既知分散（任意） |
| append_elapsed_observations | previous_as_of, as_of, half_life, time_dimを明示 |
| posterior | (...,q,d)から同時ガウス事後分布 |
| observation_noise | Trueで学習済みノイズ、Tensorで指定した予測ノイズ |

誘導点・カーネル・平均・ノイズのハイパーパラメータは固定される。通常のfitで再最適化するモデルではない。新たな観測分布に対応するため誘導点やカーネルを変更したいときは、SVGPを別途再学習して圧縮し直す。

経過時間更新では新規時刻が(previous_as_of, as_of]に含まれる必要がある。前回基準時刻は呼び出し側が管理する。初期圧縮情報は初回基準時刻に集約される。再送データを取り込むと二重学習になるため、観測の一意性を管理する。

## 7. Multi-outputと部分観測

[多出力実装](../../src/robotorchan/models/temporal/online_multioutput.py)はBoTorch ModelListに格納された学習済みscalar SVGPを独立Streamingモデルへ変換する。各出力のカーネルや誘導点数は異なってもよいが、共有入力は互換である必要がある。

update_multioutput_streaming_gpはYのNaNを未観測として扱い、有効な行だけ更新する。新規観測がない出力にも指定された忘却係数を適用する。元のModelListは変更しない。Yvarの未観測要素は利用しない。

出力相関を推論するMultiTask GPとは異なる。各出力の事後分布は独立で、部分観測が他出力の平均を直接変えることはない。PosteriorListに単一SobolQMCNormalSamplerを渡さない。出力ごとのSamplerをまとめたBoTorch ListSamplerか、獲得関数側の自動選択を利用する。

## 8. ドリフト診断と適応的再学習

[診断・Policy](../../src/robotorchan/temporal/drift.py)は予測残差、NLPD、CUSUM、更新判断を提供する。診断には新規Yを学習する前の予測平均と観測ノイズ込み分散を使う。

CUSUMStateは不変オブジェクトであり、updateが新状態と警報を返す。正負の蓄積、カウントを持つ。欠損では状態を変更しない。RetrainingPolicyは警告閾値・再学習閾値・最低間隔・最大間隔を指定できる。強い警報は最低間隔より優先される。

[単一出力適応更新](../../src/robotorchan/models/temporal/adaptive.py)の入力はモデル、新規X/Y、policy、state、observations_since_fit、必要に応じて履歴・refit関数・window_size・forgetting・allowance・time_dim。バッチ全体を更新前モデルで評価する。

| action | 実行処理 | カウンタ |
| --- | --- | --- |
| update | 固定パラメータの通常更新 | 観測件数を加算 |
| forget | 固定係数で旧情報を減衰して更新 | 観測件数を加算 |
| window_refit | 直近の保持観測で新SVGPを学習・圧縮 | 成功時に0 |
| full_refit | 全保持観測で新SVGPを学習・圧縮 | 成功時に0 |

履歴は新規バッチより前の観測だけを含む。refit関数は保持X/Yを受け取り、新しいStreamingVariationalGPを返す。再学習時は通常更新を先に実行しない。通常更新・forgetでは元モデルを変更し、再学習では新モデルを返す。返り値のmodel・state・observations_since_fitを次回に引き継ぐ。外部のrefit関数が行う副作用まではロールバックできない。

[多出力適応更新](../../src/robotorchan/models/temporal/adaptive_multioutput.py)は出力ごとにpolicy、state、カウントを受け取り、refit関数には出力indexも渡す。履歴のNaNを除いて出力別ウィンドウを作る。未観測出力のactionはskipとなり、情報・カウントを維持する。通常多出力更新の忘却とは意味が異なる。元のModelListは変更せず、結果のmodelを次回に用いる。

この適応更新は学習済み等分散Gaussianノイズによる診断を使用する。時間半減期による適応制御と異分散ノイズ診断を自動統合しているわけではない。閾値は実データの正常期間で校正する。警報は変化の証拠であって物理的原因の特定ではない。

## 9. BO・ALへの接続

更新後のモデルを既存獲得関数とOptimizerへ渡す。確認済みの構成は単目的qUCB、回帰ALのqPosteriorVariance、多目的qLogEHVI、制約付きqLogEI、Mixedのoptimize_acqf_mixedである。制約付き改善のbest_fは実行可能観測から決める。q-batchでは候補間の共分散を保持する。Mixedのカテゴリ候補は合法値に固定する。

時刻が実験で操作できない場合、予定時刻を固定し、残りの設計変数のみを最適化する。時刻を自由に動かす候補提案は、実際のスケジュールとして選択可能な場合に限る。

Fantasy・先読み・キャッシュ付き獲得関数、相関付き多出力、分類・順序回帰のStreaming学習まで一般に利用できることを保証しない。時間予測、分類、動的BOそのものの機能とは区別する。

## 10. Benchmarkと実務上の選択

[ベンチマークAPI](../../src/robotorchan/benchmarks/temporal_online.py)と[実行スクリプト](../../benchmarks/temporal/temporal_online.py)では、定常・急変・漸変・不規則時刻の同じ観測系列を用いて全再学習、Window、Weighted Exact、Streaming、Elapsed Streaming、Adaptive Streamingを比較する。結果はseed単位のJSON Linesとして集計できる。

RMSE、NLPD、95%被覆率、予測時間、更新時間、最大保持件数、登録パラメータ・バッファ容量、再学習回数を評価する。予測は更新前に計算する。初期学習時間は除外され、Adaptiveの診断に伴う再予測は更新時間に含まれる。Exact系は既知ノイズ、SVGP系は学習ノイズを用いるため同一モデルの厳密な速度比較ではない。

登録テンソル容量はピークRSSやGPU使用量ではなく、保持観測数にも実験データ生成側の保存量は含まれない。小規模実行例の性能順位を一般化しない。

運用では、まず全再学習を基準にし、変化が小さいなら固定条件付けや状態空間更新を検討する。計算予算に制約があればStreamingを選び、変化が速い場合はWindowまたは忘却・適応再学習を比較する。半減期とWindow幅の選定には、未来データを使わない時系列検証が必要である。

[時系列ベンチマーク](../../benchmarks/temporal/results/2026-12-08/README.md)のオンライン比較は初期学習を除く更新時間、予測RMSEとNLPDを区別する。更新時間が短いことは予測品質の同等性を意味しない。実データの適応と大規模予測は[応用事例Notebook](../../examples/notebooks/case_studies/README.md)を参照する。到着済み観測の選択、保持窓、忘却、ハイパーパラメータ再学習は別の操作であり、予測前に未来の観測で更新してはならない。

## 11. 障害切り分け

| 症状 | 確認事項 |
| --- | --- |
| 予測が急に不安定 | 入力スケール、カーネル、誘導点範囲、ノイズ、jitter |
| 予測区間が狭すぎる | 観測ノイズ込み分散、忘却の強さ、分散校正 |
| 再学習が多すぎる | CUSUM閾値、許容幅、正常残差の時間相関 |
| 更新が拒否される | 時刻順序、重複、dtype/device、履歴と新規バッチの境界 |
| 多出力獲得関数が失敗 | PosteriorListとListSamplerの組合せ |
| 再学習後のモデルが古い | 結果のmodelとstate・countを引き継いだか |
| メモリが増える | ExactやReplayの生履歴、外部の履歴保持、予測共分散 |

実装を組み合わせる具体例と可視化は[Notebook 78](../../examples/notebooks/78_online_temporal_gp.ipynb)にまとめる。
