# 実データ応用事例

公開データを使って、問題の定式化からモデル学習、次の評価候補の提案、逐次探索、結果の解釈までを実行します。

## 材料開発

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| コンクリートの28日圧縮強度を最大化 | [コンクリート配合の最適化](materials/concrete_strength_optimization.ipynb) | SingleTaskGP、LogEI・UCB、有限候補探索、最良観測強度とSimple Regret |
| 超電導体のY–Ba–Cu–O組成で臨界温度を最大化 | [超電導体の組成探索](materials/superconductor_composition.ipynb) | LogEI、UCB、Thompson sampling、三角図、最良組成への到達 |
| チタン合金の引張強さと表面粗さの両立 | [チタン合金の造形条件](materials/titanium_multiobjective.ipynb) | 独立GP、qLogEHVI、重み付きEI、パレート集合とHypervolume |
| チタン合金の造形条件と測定項目を同時に選択 | [チタン合金の部分測定](materials/titanium_decoupled_measurement.ipynb) | 出力別GP、EPIG / 費用、測定マスク、確認済み・推薦HV |
| 81記述子から臨界温度の高い材料を探索 | [高次元材料探索](materials/superconductor_high_dimensional.ipynb) | 全記述子GP、PCA-GP、PLS-GP、予測精度とリグレットの比較 |
| バンドギャップと相安定性の条件を満たす酸化物で誘電率を最大化 | [Materials Project由来の誘電体探索](materials/materials_project_dielectric_screening.ipynb) | 組成GPと構造特徴を加えたGP、LogEI、発見件数と単純リグレット |
| Materials Projectの既存計算を使い、限られたDFT予算で安定な酸化物結晶を探す | [WBMの費用を考慮した結晶探索](materials/wbm_oxide_cost_aware_screening.ipynb) | 389結晶候補、安価な組成モデル、組成・初期構造の残差GP、総費用と同じDFT回数での発見数 |
| 2種類のDFTで所定バンドギャップの材料を探す | [JARVISの多忠実度材料探索](materials/jarvis_band_gap_multi_fidelity.ipynb) | 384材料、Multi-Fidelity GP、2段階の費用あたり確認件数 |

## 製造プロセス・品質

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| スランプの仕様範囲内で圧縮強度を最大化 | [連続値の施工性制約](manufacturing/concrete_slump_constrained.ipynb) | 独立GP、制約付きLogEI、合格への到達率と違反率 |
| 合否が返る検査で合格配合の強度を最大化 | [二値品質制約](manufacturing/concrete_binary_quality.ipynb) | Bernoulli変分GP、Random Forest、合格確率で重み付けしたEI |
| スランプが仕様内に入る配合を推定 | [プロセスウィンドウ](manufacturing/concrete_process_window.ipynb) | 2境界Straddle、分割外予測、水量変動と確認試験候補 |
| 9つの近赤外帯域から水分推定に使う3帯域を選ぶ | [近赤外帯域の選択](manufacturing/corn_nir_band_selection.ipynb) | 組み合わせBO、COMBOグラフGP、固定分割のCV RMSE |
| 178のP3HT/CNT配合から高導電率の薄膜を探索 | [導電性薄膜の配合最適化](manufacturing/p3ht_cnt_conductivity_optimization.ipynb) | 繰り返し測定の集約、LogEI、導電率目標への到達率・到達試験数 |
| 2装置の造形データを使い、3台目の装置でTi–6Al–4Vの条件を探索 | [LPBFの装置間移管](manufacturing/lpbf_titanium_process_transfer.ipynb) | 3論文・33条件、RGPE、伸び制約下の降伏強さ |
| Zn–Ni–Co–O薄膜で透過率と導電率を両立 | [HTEM薄膜の組成・成膜条件探索](manufacturing/htem_thin_film_process_multiobjective.ipynb) | 4基板・175地点、組成と成膜条件を使うGP、qLogEHVIとHypervolume |
| 光センサー波形からLPBFの溶融状態を推定し、次の断面観察を選ぶ | [LPBFの溶融状態の能動学習](manufacturing/lpbf_optical_regime_active_learning.ipynb) | 2材料・120条件、二値変分GP、予測エントロピー、2種類の試験片分割と誤判定率 |
| 新しい切削工具で次に逃げ面摩耗を検査する時点を選ぶ | [NASA切削工具摩耗の時系列能動学習](manufacturing/nasa_milling_wear_temporal_learning.ipynb) | 既存工具データ、時間カーネル、同じ検査回数での測定前RMSE・MAE |

## 工学設計

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| 暖房負荷の上限を満たす設計の冷房負荷を最小化 | [建物の冷暖房負荷](engineering/building_energy_optimization.ipynb) | Ecotect、独立GP、制約付きLogEI、実行可能解への到達率 |
| 風洞試験の指定3周波数の最大音圧レベルを最小化 | [翼の騒音低減](engineering/airfoil_noise_optimization.ipynb) | 最大値による目的の集約、LogEI、音圧の周波数別表示 |
| フルード数0.40で残余抵抗を最小化 | [ヨット船型の残余抵抗](engineering/yacht_resistance_optimization.ipynb) | 有限候補のLogEI、設計変数への投影、最良観測船型の速度特性 |
| 速度がばらつくときの最大抵抗を最小化 | [船型のロバスト最適化](engineering/yacht_speed_robust_optimization.ipynb) | InputPerturbation、WorstCase、3速度での実測リグレット |

## 能動学習

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| 27特徴量から鋼板の7種類の表面欠陥を学ぶ | [鋼板欠陥の多クラス分類](active_learning/steel_defect_multiclass.ipynb) | 多クラス変分GP、Macro-F1・Log loss |
| 理化学測定値から赤ワイン品質の3段階を学ぶ | [赤ワインの順序回帰](active_learning/wine_quality_ordinal.ipynb) | 順序GP、Ranked Probability Score・順序MAE |
| 粒形状から精米の2品種を学ぶ | [精米の二値分類](active_learning/rice_variety_binary.ipynb) | Bernoulli変分GP、AUROC・Brierスコア |
| 近赤外スペクトルから次に参照水分を測る試料を選ぶ | [水分測定の回帰能動学習](active_learning/corn_nir_moisture_active_learning.ipynb) | 141波長のPCA、事後標準偏差、RMSE・MAE |
| Fe–Ga–Pd組成傾斜膜のXRDピークが現れる境界を探す | [実測XRDの境界探索](active_learning/fegapd_xrd_peak_boundary.ipynb) | 278地点、Straddle、評価用地点の領域IoUと境界辺F1 |

分類の3事例ではRandomと予測Entropyを実行します。Margin、BALD、Probability Varianceによる候補提案も確認できます。

## 時系列モデリング・予測

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| CO濃度の1〜6時間先予測 | [大気質の将来予測](temporal/air_quality_forecasting.ipynb) | Matérn・局所周期GP、Rolling Origin、RMSE・NLPD・CRPS |
| 家庭用電力の短期予測 | [電力消費の確率的予測](temporal/household_power_forecasting.ipynb) | 周期性、状態空間GP、予測区間、ホライズン別比較 |
| 電力消費の潜在成分推定 | [加法GPによる成分分解](temporal/household_power_decomposition.ipynb) | 線形・周期・Matérn成分、成分事後分布と再構成 |

| 3地点のPM2.5の将来予測 | [多変量・非同期センサー予測](temporal/beijing_multioutput_forecast.ipynb) | 独立GP、多出力状態空間GP、非同期観測 |
| センサー欠損区間の復元 | [センサーデータの欠損補間](temporal/beijing_sensor_gap_reconstruction.ipynb) | 線形補間、独立GP、状態空間平滑化 |
| 電力消費の大規模GP比較 | [大規模時系列GP](temporal/power_scalable_gp.ipynb) | Exact、SKI、SVGP、Local、State Space、計算時間 |
| 電力消費の逐次予測と更新 | [オンライン時系列GP](temporal/power_online_gp.ipynb) | 全履歴再学習、Window、Streaming、時間忘却 |
| 外部因子を含むCO濃度予測 | [GP-NARXによる予測](temporal/air_quality_narx.ipynb) | 履歴特徴量、線形NARX、GP-NAR、GP-NARX |
| 将来の濃度レベルの推定 | [二値・順序分類](temporal/air_quality_future_classification.ipynb) | 分類GP、NLL、Brier、RPS |
| 油圧設備の状態推定 | [設備状態推定](temporal/hydraulic_condition_estimation.ipynb) | センサー履歴、順序GP、クラス分布、多数派基準 |
| 未観測地点へのPM2.5予測 | [地理的な時空間GP](temporal/beijing_spatiotemporal_gp.ipynb) | 和・積カーネル、地点除外評価 |
| 測定時刻を選んで予測を改善 | [Temporal Active Learning](temporal/air_quality_temporal_al.ipynb) | Random、Uncertainty、IVR |
| 費用と期限に応じた測定項目・時刻の選択 | [Decoupled Temporal AL](temporal/air_quality_decoupled_temporal_al.ipynb) | EPIG、部分測定、観測到着時刻 |

時系列事例ではUCIの原ZIPを初回実行時に取得してキャッシュします。通常CIとは別の手動実行区分です。既存の `--only` オプションで個別に実行できます。

```sh
python examples/run_notebooks.py --only air_quality_forecasting.ipynb
```

## 手法から探す

| やりたいこと | Notebook |
| --- | --- |
| 少ない測定で単一の物性・性能を最適化する | [コンクリート強度](materials/concrete_strength_optimization.ipynb)、[超電導体組成](materials/superconductor_composition.ipynb)、[翼の騒音](engineering/airfoil_noise_optimization.ipynb)、[ヨットの残余抵抗](engineering/yacht_resistance_optimization.ipynb) |
| 複数の目的からトレードオフを選ぶ | [チタン合金の多目的最適化](materials/titanium_multiobjective.ipynb) |
| 一部の物性を選んで測定し、測定費用を配分する | [チタン合金の部分測定](materials/titanium_decoupled_measurement.ipynb) |
| 多数の特徴量をGPや次元削減で扱う | [高次元材料探索](materials/superconductor_high_dimensional.ipynb) |
| 測定値による制約を守りながら探索する | [連続値の施工性制約](manufacturing/concrete_slump_constrained.ipynb)、[建物の冷暖房負荷](engineering/building_energy_optimization.ipynb) |
| 合否ラベルによる制約を守りながら探索する | [二値品質制約](manufacturing/concrete_binary_quality.ipynb) |
| 仕様内領域と確認試験候補を求める | [プロセスウィンドウ](manufacturing/concrete_process_window.ipynb) |
| 次にラベルを付ける候補を選ぶ | [精米の二値分類](active_learning/rice_variety_binary.ipynb)、[鋼板欠陥の多クラス分類](active_learning/steel_defect_multiclass.ipynb)、[赤ワインの順序回帰](active_learning/wine_quality_ordinal.ipynb) |
| 制限付きの二値組み合わせを探索する | [近赤外帯域の選択](manufacturing/corn_nir_band_selection.ipynb) |
| 設定した入力値がずれた場合の性能を重視する | [船型のロバスト最適化](engineering/yacht_speed_robust_optimization.ipynb) |
| スペクトルから次に測る連続量のラベルを選ぶ | [水分測定の回帰能動学習](active_learning/corn_nir_moisture_active_learning.ipynb) |
| 組成が同じ候補を結晶構造の情報で区別する | [Materials Project由来の誘電体探索](materials/materials_project_dielectric_screening.ipynb) |
| 複数回測定した配合の平均で試験候補を選ぶ | [導電性薄膜の配合最適化](manufacturing/p3ht_cnt_conductivity_optimization.ipynb) |
| 回折ピークが現れる境界から次にXRDを測る組成を選ぶ | [実測XRDの境界探索](active_learning/fegapd_xrd_peak_boundary.ipynb) |
| 既存の装置データを使い、別の装置で条件を絞る | [LPBFの装置間移管](manufacturing/lpbf_titanium_process_transfer.ipynb) |
| 組成と成膜条件から、光学・電気特性のトレードオフを探索する | [HTEM薄膜の組成・成膜条件探索](manufacturing/htem_thin_film_process_multiobjective.ipynb) |
| 光センサー波形から次に断面観察する条件を選ぶ | [LPBFの溶融状態の能動学習](manufacturing/lpbf_optical_regime_active_learning.ipynb) |
| 安価な推定を利用してDFT計算の順番を決める | [WBMの費用を考慮した結晶探索](materials/wbm_oxide_cost_aware_screening.ipynb) |
| 過去の工具計測を利用して、次の検査時点を選ぶ | [NASA切削工具摩耗の時系列能動学習](manufacturing/nasa_milling_wear_temporal_learning.ipynb) |
| 材料と計算忠実度を選択する | [JARVISの多忠実度材料探索](materials/jarvis_band_gap_multi_fidelity.ipynb) |

## 実測をこれから集める研究計画

[誘電体セラミックスの研究計画](../research_workflows/dielectric_ceramic_experiment_design.ipynb)は、
組成と焼成条件から次の1件を選び、温度別の誘電測定と室温XRDの結果で更新する例です。
合成測定で動作を確認する場合も実測CSVを使う場合も、ランナーの `--only dielectric_ceramic_experiment_design.ipynb` で実行できます。

## 実行方法

リポジトリのルートで依存関係を導入します。

```sh
python -m pip install -e ".[examples,dataframe]" scikit-learn
```

JupyterLabで読む場合は同じ環境から `python -m jupyterlab` を起動し、先頭からセルを実行します。
端末からは、次のコマンドで登録済みの全事例を実行できます。時系列事例は初回に原データ取得のためネットワーク接続が必要です。

```sh
python examples/run_notebooks.py --case-studies
```

個別の事例は `--only` で指定できます。複数の事例を選ぶときは `--only` を繰り返します。

```sh
python examples/run_notebooks.py --only titanium_decoupled_measurement.ipynb
```

| 実行内容 | 選び方と評価範囲 |
| --- | --- |
| Tutorial | 既定。1シードで初期観測、モデル更新、候補提案、Randomを含む短い逐次比較を実行 |
| Comparison | 起動前に環境変数 `ROBOTORCHAN_CASE_STUDY_MODE` を `comparison` に設定。同じ初期観測と予算で複数の手法を少数シードで比較 |
| Published Benchmark | 対応する公開結果がある事例で実行。保存済みの試行や集計を検証し、性能と対応差の区間を確認 |

Comparisonの実行例です。設定後にJupyterLabを起動する場合は、同じ端末から起動します。

```sh
ROBOTORCHAN_CASE_STUDY_MODE=comparison python examples/run_notebooks.py --case-studies
```

```powershell
$env:ROBOTORCHAN_CASE_STUDY_MODE = "comparison"
python examples/run_notebooks.py --case-studies
Remove-Item Env:ROBOTORCHAN_CASE_STUDY_MODE
```

## データと比較結果

材料・製造・工学・能動学習の26事例ではチェックアウトに同梱されたデータを利用できます。時系列事例はUCIの原データを取得・キャッシュします。Notebookの冒頭で出典、ライセンス、SHA-256、実行条件を確認できます。
コンクリートと工学設計は検証済みの原データから候補表を作ります。建物の冷暖房負荷はEcotectによるシミュレーション値です。
超電導体とチタン合金は元データの出典を記録した候補表を、分類・能動学習は原ZIPを使います。
近赤外スペクトルは、参照水分値を含むトウモロコシの原CSVを同梱しています。
誘電体は公開DFPT計算とMaterials Project由来の相安定性を結合した候補表を使います。
導電性薄膜は公開CSVから作成した配合別の実測平均を使います。両事例とも通常の実行にAPIキーは不要です。
装置間移管とHTEM薄膜の事例も、出典とチェックサムを記録した固定候補表を使います。
LPBFの溶融状態推定では光計測から抽出した特徴量と顕微鏡観察の判定を、WBMの結晶探索ではMPの既存計算とWBMのDFT評価値を同梱しています。
WBMの緩和前構造から抽出した記述子と、JARVISの2種類の計算値も同梱しています。
切削工具の時系列能動学習ではNASAの実測VBと切削条件を同梱しています。
既定のデータキャッシュは `~/.cache/robotorchan/case_studies` です。
`ROBOTORCHAN_CASE_STUDY_CACHE` で書き込み先を指定できます。

候補の選択には、取得済みの観測値やラベルで学習したモデルを使います。
既知のモデル・獲得関数は公開コンストラクタから直接生成します。手法名で切り替える比較やFactoryの説明ではFactoryも利用します。
固定の候補カタログを使う事例は、連続最適化に置き換えず、未評価の合法候補のみをスコアで順位付けします。選んだ候補を評価すると、その目的値やラベルが学習データに加わります。
既知の全体最良値は探索のリグレットを計算するための基準です。分類の固定評価集合は予測性能を測るために使います。
Notebookで新たに回した少数シードの比較と、公開ベンチマークの保存済み結果は対応する事例で別に表示します。誘電体、導電性薄膜、帯域選択、水分の回帰能動学習、船型のロバスト最適化はNotebook内で手法を比較します。

- [データの出典と配布条件](../../../benchmarks/cross_library/data/README.md)
- [主要10事例の実行予算と結果](../../../benchmarks/cross_library/results/case_studies/README.md)
- [二値品質制約の評価](../../../benchmarks/cross_library/results/case_studies/binary_quality_constraint/README.md)
- [スランプのプロセスウィンドウの評価](../../../benchmarks/cross_library/results/case_studies/concrete_process_window/README.md)
- [赤ワイン・精米の能動学習の評価](../../../benchmarks/cross_library/results/case_studies/observational_classification/README.md)
- [機能別Notebook一覧](../../README.md)
