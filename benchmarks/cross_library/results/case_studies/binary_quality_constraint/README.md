# 合否だけが返る品質検査でのコンクリート配合探索

[実行Notebook](../../../../../examples/notebooks/case_studies/manufacturing/concrete_binary_quality.ipynb)で、合格確率の学習から候補の提案まで試せます。

7成分で決まる実測103配合から、施工性の条件を満たし、28日圧縮強度が高い配合を探す。合否はスランプが10～20 cmの範囲に入るかで決める。この範囲はベンチマークの比較条件で、カタログでは24配合が合格し、そのうち最大強度は43.95 MPaだった。二値制約の手法には、配合を評価した時点で圧縮強度と合否だけを返す。

元データは I-Cheng Yeh (2007), *Concrete Slump Test*, UCI Machine Learning Repository。元データをCC BY 4.0に基づいて利用し、スランプから合否を導出した。連続値を使った[先行事例](../extended/README.md)と同じカタログ・閾値を使う。[原データと引用情報](https://doi.org/10.24432/C5FG7D)

## 比較方法

各シードで共通の初期4配合を選び、その後8配合を1点ずつ評価する。初期4配合の選定に合否や強度は使わない。7入力は候補プール全体の入力範囲で0～1に変換する。どの方針も候補を重複評価しない。

| 方針 | 候補選定に使う情報 |
| --- | --- |
| ランダム | 未評価候補を一様に選ぶ |
| 二値分類GP | robotorchanの変分二値分類GPで、観測済みの合否から合格確率を推定する。学習は35エポック |
| Random Forest | robotorchanのscikit-learnアダプターで同じ合否を使う。決定木は64本 |
| 連続制約GP | 観測済みスランプの測定値から、回帰GPで区間に入る確率を推定する。測定値まで取得できる場合の参照条件 |

二値手法と連続制約の参照条件は、圧縮強度のモデルに同じExact GPを使う。合格配合が見つかるまでは合格確率で選び、見つかった後は合格済みの最大強度に対する期待改善量に合格確率を掛けて選ぶ。記録済みの圧縮強度は、合否にかかわらず目的値モデルに使う。二値手法で合否が片方しか観測されていない間は、Beta(1, 1)事前分布から求めた一定の合格確率を使う。最高スコアが同じ候補はランダムに選び、Random Forestが全候補の確率をゼロと予測した場合も同じルールで処理する。

## 結果

4方針 × 25シードの100試行が完走した。予備実行8試行の候補履歴と観測値は、本評価の該当試行と一致した。二値分類GPの24試行で入力検査の警告が発生し、試行ログに記録した。

| 方針 | 合格配合を発見 | 追加8評価での不合格率 ↓ | 合格配合中の最大強度との差 ↓ |
| --- | ---: | ---: | ---: |
| ランダム | 24/25 | 79.5% | 5.86 MPa |
| 二値分類GP | 24/25 | 84.5% | 6.17 MPa |
| Random Forest | 24/25 | 79.0% | 5.22 MPa |
| 連続制約GP | 23/25 | 88.5% | 6.70 MPa |

強度差は、合格配合を見つけた試行について、カタログの合格配合中の最大強度と予算内に観測した合格配合の最大強度との差を平均した。手法間の差は、同一シードを対にして評価した。

- Random Forestの不合格率は、二値分類GPより5.5ポイント、連続制約GPより9.5ポイント低かった。対応差の95%区間はそれぞれ0.5～10.5ポイント、3.0～16.0ポイントの低下。
- ランダムとの差は、Random Forestの不合格率で−0.5ポイント（95%区間 −6.5～6.0ポイント）、合格配合中の最大強度との差で−0.65 MPa（−2.23～0.95 MPa）。この予算では、どちらも区間がゼロを含んだ。

![合格配合を発見した試行の割合、探索中の不合格率、合格配合の強度差](learning-curves.png)

区間は対応ブートストラップ10,000回の95%区間で、多重比較補正は行っていない。合格配合が未観測の試行では強度差を欠損とし、対応比較では両方に値のあるシードを用いる。結果はこの固定候補集合、閾値、12評価の条件に対応する。合格確率は候補を順位付けするために使い、品質の保証は実際の観測で判定する。

## 再現

リポジトリのルートで実行する。実行時のPythonと主要依存バージョンは[マニフェスト](manifest.json)を参照する。作図はmatplotlib 3.10.8、スレッド制御はthreadpoolctl 3.8.0を使った。元データのハッシュは既存のPhase 9ランナーと同じものを検証する。

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.cross_library.case_studies.binary_quality_constraint \
  --data-dir results/quality-data --output results/binary-quality --workers 6
python -m benchmarks.cross_library.case_studies.binary_quality_constraint_report \
  results/binary-quality results/binary-quality-report --data-dir results/quality-data
```

第2コマンドの最初の引数にこのレポートのディレクトリを渡すと、保存済みの試行ログからも再集計できる。候補IDは元データ行の0始まり。集計スクリプトが初期観測、評価予算、同一候補の再評価の有無、各配合の強度と合否を検証する。

- [試行ログ](trials.jsonl)
- [最終指標](summary.csv)、[評価数ごとの推移](curves.csv)、[対応差と95%区間](paired.csv)
- [実験ランナー](../../../case_studies/binary_quality_constraint.py)、[検証・集計スクリプト](../../../case_studies/binary_quality_constraint_report.py)
- [分類制約のNotebook](../../../../../examples/notebooks/61_heterogeneous_classification_constraints.ipynb)
