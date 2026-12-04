# ベイズ最適化・能動学習のライブラリ比較

[English report](report_en.md) · [再現手順](reproduction.md) · [実行可能Notebook](../../../benchmarks/notebooks/cross_library_comparison.ipynb) · [最終検証](verification.md) · [実データ応用事例](../../../examples/notebooks/case_studies/README.md)

robotorchanのBoTorch互換の実行経路を確認し、標準設定を使った他ライブラリとの比較、モデルとOptimizer単体、能動学習、公開データでの実用評価を行いました。主な比較対象はBoTorch、Ax、Optuna、BayBE、BoFireです。分類にはscikit-learnやscikit-activemlも含めています。問題と手法の組み合わせは各実験のマニフェストに記録しています。

## 何を揃えたか

| 比較 | 揃えた条件 | 読み取れること |
| --- | --- | --- |
| Mode A（標準構成） | 問題、初期観測、評価予算。同じ条件で各アダプターの標準構成を使用 | モデル、獲得関数、探索、APIの扱いを含む構成全体の差 |
| Mode B（アルゴリズム整合） | 共通条件に加え、対象間でモデル・学習・獲得関数・候補探索を可能な範囲で揃える | 指定した設定での候補や予測の一致 |
| Mode C（推奨構成） | 共通条件の下で事前指定した構成を使用 | 指定した構成への切り替えが特定問題に与える影響 |
| モデル・Optimizer単体 | 訓練・評価分割、または固定したモデル、事後分布、獲得関数 | 学習・予測の性質、または獲得関数探索の質と費用 |
| 能動学習・実用データ | 共通の初期観測、評価点数・ラベル数・累積費用のいずれか。同じシードで方針を比較 | 固定の候補集合、ラベル費用や測定費用の仮定の下での差 |

## 主な結果

| 観点 | 測定結果 | 根拠 |
| --- | --- | --- |
| 基本BOでの一致 | BraninのMode BではrobotorchanとBoTorchの提案1,000点が全25組で一致。MixedのMode Aでも指定した経路の提案1,200点が一致 | [Optimization](../../../benchmarks/cross_library/results/optimization/README.md) |
| 比較の完走と品質 | Phase 4の1,725予定件数は、成功1,699、失敗2、結果記録前のタイムアウト24。タイムアウトはBoFireのBranin–Currinの当該設定で発生 | [試行結果の記録](../../../benchmarks/cross_library/results/optimization/trial-outcomes.csv) |
| モデルと探索の切り分け | 同じExact GPの回帰指標は一致。固定獲得関数の直接BoTorch経路とrobotorchanの探索は、50組で座標・獲得値・評価回数が一致 | [Surrogates](../../../benchmarks/cross_library/results/surrogates/README.md) · [Acquisition optimizers](../../../benchmarks/cross_library/results/acquisition_optimizers/README.md) |
| 高度なBOの費用と報酬 | 入力摂動を考慮した取得でデプロイ時リグレットの平均差は−0.0902。2ステップ先読みとLogEIの最終リグレット差の95%区間はゼロを含み、提案時間の平均差は+27.36秒 | [Advanced BO](../../../benchmarks/cross_library/results/advanced_bo/README.md) |
| 能動学習の指標 | 合成回帰の分散取得と二値分類のエントロピー取得は、それぞれランダムよりRMSEとBrier scoreを改善。多クラスのlog lossは比較した条件でscikit-learnとscikit-activemlが有利 | [Active Learning](../../../benchmarks/cross_library/results/active_learning/README.md) |
| APIと実験管理 | robotorchanの低層・Factory・Study経路、外部ライブラリの経路を共通シナリオで実行。Studyで試行IDを用いた外部評価と履歴復元を確認 | [Workflows](../../../benchmarks/cross_library/results/workflows/README.md) |
| 実用問題 | 公開データ8件の10事例で1,125試行が完走。7事例の指定したmatched比較で、BoTorchとrobotorchanの候補履歴が全175組で一致 | [Case Studies](../../../benchmarks/cross_library/results/case_studies/overview.md) |

追加評価では、赤ワインの品質を順序分類、精米の品種を二値分類として扱い、各25シードを4条件で比較しました。赤ワインではGPのエントロピー取得でRPSが悪化し、精米ではロジスティック回帰のエントロピー取得でAUROCが向上しました。[公開データによる分類比較](../../../benchmarks/cross_library/results/case_studies/observational_classification/README.md)

## 自分の課題で判断するとき

- **モデル・獲得関数を明示したい場合**。BoTorchの事後分布・獲得関数を利用し、robotorchanのFactoryで構成を扱う経路が使えます。表データや試行管理を重視する場合は、Study、BayBE、BoFire、Optuna、Axのデータ形式と保存範囲を比較してください。検証したStudyの履歴復元では、乱数やモデルを含む探索軌道の厳密な復元は評価対象外です。[API比較](../../../benchmarks/cross_library/results/workflows/README.md)
- **制約付き探索の場合**。探索中の違反率も確認します。ランダムから実行可能性で重み付けするGP方針に変えたとき、建物設計の暖房上限違反率は63.7%から6.0%に低下し、施工性付き配合のスランプ違反率は81.0%から88.5%に上昇しました。[実用比較](../../../benchmarks/cross_library/results/case_studies/overview.md)
- **ラベル費用や測定費用が重要な場合**。鋼板の変分GPではエントロピー取得でMacro-F1が平均0.081増加し、log lossも平均0.109増加しました。チタン合金では、一括EPIGが確認済みのハイパーボリュームで部分EPIGを上回りました。推薦3条件の事後評価では、部分EPIGと一括EPIGの差の95%区間が両費用比でゼロを含みました。実測値の確認と予測による候補の絞り込みでは、評価指標が異なります。[鋼板](../../../benchmarks/cross_library/results/case_studies/learning/README.md) · [チタン合金](../../../benchmarks/cross_library/results/case_studies/cost/README.md)

## 結果の適用範囲

数値は固定したバージョン、設定と予算に対応します。対応差は同じ初期観測を共有するシードで計算し、指標を計算できる組数も併記しました。区間は対比ごとのものであり、問題全体の順位は設定していません。CPU時間は実行ホスト、並列条件と計測区間に依存します。実用比較の候補は公開データに収録された条件に限り、実ラインでの効果は別途評価が必要です。建物設計の観測値はシミュレーション、チタン合金の部分観測の費用比は仮定です。

選好GPの初期学習失敗と、鋼板分類での数値警告は再現条件を記録しました。診断結果と改善の優先順位は[比較総括](../../../benchmarks/cross_library/results/findings_and_validation/README.md)を参照してください。データの引用、評価方法の文献、環境の固定方法は[再現手順](reproduction.md)と各比較レポートから確認できます。
