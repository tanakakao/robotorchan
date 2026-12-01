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

## 製造プロセス・品質

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| スランプの仕様範囲内で圧縮強度を最大化 | [連続値の施工性制約](manufacturing/concrete_slump_constrained.ipynb) | 独立GP、制約付きLogEI、合格への到達率と違反率 |
| 合否が返る検査で合格配合の強度を最大化 | [二値品質制約](manufacturing/concrete_binary_quality.ipynb) | Bernoulli変分GP、Random Forest、合格確率で重み付けしたEI |
| スランプが仕様内に入る配合を推定 | [プロセスウィンドウ](manufacturing/concrete_process_window.ipynb) | 2境界Straddle、分割外予測、水量変動と確認試験候補 |

## 工学設計

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| 暖房負荷の上限を満たす設計の冷房負荷を最小化 | [建物の冷暖房負荷](engineering/building_energy_optimization.ipynb) | Ecotect、独立GP、制約付きLogEI、実行可能解への到達率 |
| 風洞試験の指定3周波数の最大音圧レベルを最小化 | [翼の騒音低減](engineering/airfoil_noise_optimization.ipynb) | 最大値による目的の集約、LogEI、音圧の周波数別表示 |
| フルード数0.40で残余抵抗を最小化 | [ヨット船型の残余抵抗](engineering/yacht_resistance_optimization.ipynb) | 有限候補のLogEI、設計変数への投影、最良観測船型の速度特性 |

## 分類・能動学習

| データ・課題 | Notebook | 主な手法と評価 |
| --- | --- | --- |
| 27特徴量から鋼板の7種類の表面欠陥を学ぶ | [鋼板欠陥の多クラス分類](active_learning/steel_defect_multiclass.ipynb) | 多クラス変分GP、Macro-F1・Log loss |
| 理化学測定値から赤ワイン品質の3段階を学ぶ | [赤ワインの順序回帰](active_learning/wine_quality_ordinal.ipynb) | 順序GP、Ranked Probability Score・順序MAE |
| 粒形状から精米の2品種を学ぶ | [精米の二値分類](active_learning/rice_variety_binary.ipynb) | Bernoulli変分GP、AUROC・Brierスコア |

各事例でRandomと予測Entropyを実行します。Margin、BALD、Probability Varianceによる候補提案も確認できます。

## 実行方法

リポジトリのルートで依存関係を導入し、JupyterLabを起動します。

```sh
python -m pip install -e ".[examples,dataframe]"
python -m jupyterlab
```

Notebookのカーネルが同じPython環境を使っていることを確認し、上から順番に実行します。
コンクリートと工学設計の原データは [CC BY 4.0の同梱データ](../../../benchmarks/cross_library/data/README.md)
から展開されます。超電導体とチタン合金は同梱の候補表を、分類・能動学習は同梱の原ZIPをSHA-256で照合して読み込みます。
既定のデータキャッシュは `~/.cache/robotorchan/case_studies` です。
`ROBOTORCHAN_CASE_STUDY_CACHE` で書き込み可能な別のフォルダを指定できます。

| 実行内容 | 選び方 |
| --- | --- |
| Tutorial | 既定で実行。1シードで観測、モデル更新、候補提案、Randomとの比較まで確認 |
| Comparison | `python -m pip install scikit-learn` を実行し、Notebookの冒頭で `MODE = "comparison"` を指定 |
| Published Benchmark | 両モードで実行。保存済みの試行と集計ファイルを読み込み、対応差と95%区間を再計算 |

端末からTutorialを実行確認できます。次は分類・能動学習の3事例を実行する例です。Comparisonを実行する場合は、実行前に
環境変数 `ROBOTORCHAN_CASE_STUDY_MODE=comparison` を設定します。

```sh
python examples/run_notebooks.py \
  --only steel_defect_multiclass.ipynb \
  --only wine_quality_ordinal.ipynb \
  --only rice_variety_binary.ipynb
```

- [機能別Notebook一覧](../../README.md)
- [実データベンチマークの測定条件と結果](../../../benchmarks/cross_library/case-studies-results/README.md)
