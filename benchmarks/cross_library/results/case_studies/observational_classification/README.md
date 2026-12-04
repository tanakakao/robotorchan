# 赤ワインの品質と精米の品種を少数ラベルで学ぶ

[赤ワインの順序回帰](../../../../../examples/notebooks/case_studies/active_learning/wine_quality_ordinal.ipynb)と[精米の二値分類](../../../../../examples/notebooks/case_studies/active_learning/rice_variety_binary.ipynb)のNotebookで、次に取得するラベルを選べます。

公開データの測定済みサンプルを使い、評価用データを固定した上で、候補プールからどのサンプルのラベルを取得するかを比較した。GPとロジスティック回帰について、ランダム取得と予測エントロピーによる取得を同じ初期ラベルから実行した。

| 事例 | 入力と予測対象 | 候補プール / 評価の件数 | 初期 → 最終ラベル数 |
| --- | --- | ---: | ---: |
| 赤ワインの品質 | 11種類の理化学測定値から官能評価の順序を予測。元の点数を5以下、6、7以上にまとめた | 1,279 / 320 | 12 → 28 |
| 精米の品種 | 7種類の画像由来の粒形状特徴から Cammeo と Osmancik を判別 | 3,048 / 762 | 8 → 24 |

赤ワインは [Wine Quality（Cortez et al.）](https://archive.ics.uci.edu/dataset/186/wine+quality)、精米は [Rice Cammeo and Osmancik（Cinar and Koklu）](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) を使用した。いずれも UCI Machine Learning Repository の CC BY 4.0 データで、原本の ZIP はマニフェスト記載の SHA-256 で照合する。

## 比較条件

特徴量が完全に一致する行を同じグループとし、層化グループ交差検証の最初の分割を固定した。標準化は候補プールの特徴量だけで行い、各シードの初期ラベルはプール内からクラスごとに4件ずつ取得した。その後は既知ラベルを用いて毎ラウンド学習し、未取得候補から重複なしで4件を選択した。エントロピー方針では各候補を個別に採点し、上位4件を選んだ。

robotorchanの順序・二値分類GPはいずれも35エポックで学習した。scikit-learnのロジスティック回帰は正則化パラメータを C=1 とした。ワイン用の多項ロジスティック回帰はクラス順序を仮定しない。したがって、モデル間の差には順序の扱いも含まれる。

## 最終予算での結果

2事例 × 4条件 × 25シードの計200試行が完走した。RPSは累積クラス確率の誤差で、小さいほど良い。AUROCは品種の順位付け性能で、大きいほど良い。

| モデルと取得方針 | 赤ワインの平均RPS ↓ | 精米の平均AUROC ↑ |
| --- | ---: | ---: |
| GP・ランダム | 0.1775 | 0.9495 |
| GP・エントロピー | 0.1867 | 0.9439 |
| ロジスティック回帰・ランダム | 0.1850 | 0.9718 |
| ロジスティック回帰・エントロピー | 0.1908 | 0.9756 |

赤ワインでは、GPのエントロピー取得でRPSが平均0.0092上昇した。ランダム取得との差の対応ブートストラップ95%区間は [0.0047, 0.0138] で、この設定では確率予測の誤差が増えた。順序MAEの対応差の区間はゼロを含んだ。

精米では、ロジスティック回帰のエントロピー取得でAUROCが平均0.0038上がり、対応95%区間は [0.0011, 0.0067] だった。Brierスコアも平均0.0055低下し、予測確率の誤差が小さくなった。GPのAUROCの対応差の区間はゼロを含んだ。

![赤ワインのRPSと精米のAUROCの学習曲線](learning-curves.png)

区間は固定した評価集合上の同一シードの試行を対にして求めた。多重比較補正は行っていない。結果の範囲は、収録された候補、固定の分割、同一費用を仮定したラベル予算に限られる。ワインの品質は官能評価と区分法に依存し、精米の結果は別の品種・撮影条件には外部検証を要する。学習曲線の帯はシード間の四分位範囲を示す。

## 成果物と再現

- [マニフェスト](manifest.json) と [試行ログ](trials.jsonl)
- [最終指標](summary.csv)、[学習曲線データ](curves.csv)、[対応差と95%区間](paired.csv)
- [実験ランナー](../../../case_studies/observational_classification.py) と [検証・集計スクリプト](../../../case_studies/observational_classification_report.py)

実行環境の依存バージョンはマニフェストを参照する。作図には matplotlib を使用する。リポジトリのルートから実行する。実行時の共通基盤はコミット `45fb119354c1ef321ad5edad9abd09f9ca8f7a12` に基づく。

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.case_studies.observational_classification \
  --data-dir results/observational-data --output results/observational-classification --workers 6
python -m benchmarks.cross_library.case_studies.observational_classification_report \
  results/observational-classification results/observational-report --data-dir results/observational-data
```

保存済み試行を照合・再集計するには、第2コマンドの最初の引数にこの成果物のディレクトリを指定する。
