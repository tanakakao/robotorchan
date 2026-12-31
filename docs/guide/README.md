# 理論と実装をつなぐ日本語技術ガイド — 章構成

## 逆問題・ベイズ逆解析・SBI

[理論](../theory/38_inverse_problems.md) ・ [API と移行ガイド](38_inverse_problems.md) ・ [演習 114〜116](../../examples/README.md#逆問題ベイズ逆解析sbi)

## 可視化

[可視化APIとレポート向け設定](visualization.md)

## ベイズ実験計画・不確実性定量化・感度分析

- ベイズ実験計画（EIG、Gaussian optimal design、EVSI、頑健・逐次設計）:
  [理論](../theory/acquisition/09_active_learning.md) /
  [実装ガイド](acquisition/09_active_learning.md) /
  [Notebook 35](../../examples/notebooks/35_regression_active_learning.ipynb)
- UQ: [理論](../theory/34_uncertainty_quantification.md) / [実装ガイド](34_uncertainty_quantification.md) /
  [Notebook 101](../../examples/notebooks/101_uncertainty_quantification.ipynb)
- 感度分析: [理論](../theory/35_sensitivity_analysis.md) / [実装ガイド](35_sensitivity_analysis.md) /
  [Notebook 102](../../examples/notebooks/102_sensitivity_analysis.ipynb)
- UQ能動学習・ロバストBO: [理論](../theory/36_uq_active_learning_robust_bo.md) /
  [実装ガイド](36_uq_active_learning_robust_bo.md) /
  [Notebook 103](../../examples/notebooks/103_uq_active_learning_robust_bo.ipynb)

## 分類GP：二値・マルチクラス・順序分類

- [二値分類の理論](../theory/24_classification.md) / [実装ガイド](24_classification.md)
- [マルチクラス分類の理論](../theory/30_multiclass_classification.md) / [実装ガイド](30_multiclass_classification.md) / [Notebook 30](../../examples/notebooks/30_multiclass_classification_active_learning.ipynb)
- [順序分類の理論](../theory/31_ordinal_classification.md) / [実装ガイド](31_ordinal_classification.md) / [Notebook 31](../../examples/notebooks/31_ordinal_classification_active_learning.ipynb)

## 異種モデルの分類制約付きベイズ最適化

- [理論](../theory/32_heterogeneous_classification_constraints.md)
- [実装ガイド](32_heterogeneous_classification_constraints.md)
- [単目的・多目的回帰 × 多クラス／順序分類 Notebook](../../examples/notebooks/61_heterogeneous_classification_constraints.ipynb)

## Contextual Bayesian Optimization

- [Contextual BOの理論](../theory/29_contextual_bayesian_optimization.md)
- [Contextual BO：理論と実装の対応](29_contextual_bayesian_optimization.md)


## Causal Bayesian Optimization

- [Causal BOの理論](../theory/28_causal_bayesian_optimization.md)
- [因果BO：理論と実装の対応](28_causal_bayesian_optimization.md)
- [介入候補提案・Ask-and-Tell Notebook](../../examples/notebooks/58_causal_bayesian_optimization.ipynb)
- [比較・Benchmark Notebook](../../benchmarks/notebooks/causal_bo.ipynb)

## Combinatorial Bayesian Optimization

- [組合せBO：理論と実装の対応](27_combinatorial_bayesian_optimization.md)
- [実行Notebook](../../examples/notebooks/53_combinatorial_bayesian_optimization.ipynb)

## Transfer Bayesian Optimization

- [Transfer BO：理論と実装の対応](26_transfer_bayesian_optimization.md)
- [実行Notebook](../../examples/notebooks/52_transfer_bayesian_optimization.ipynb)

## Decoupled Bayesian Optimization

- [理論第33章](../theory/33_decoupled_bayesian_optimization.md) / [実装ガイド](33_decoupled_bayesian_optimization.md) / [Notebook 65](../../examples/notebooks/65_decoupled_bo_basics.ipynb)


## Physics-informed GP・最適化の学習経路

物理知識の利用箇所に応じて、以下の理論・実装・実行例を選択します。
すべてを一つの専用モデルに統合する必要はありません。

| 目的 | Theory | Guide | Notebook |
| --- | --- | --- | --- |
| 物理平均・座標・外部確率モデル | [基礎](../theory/physics_informed_foundation.md) | [基礎](physics_informed_foundation.md) | [92](../../examples/notebooks/92_physics_informed_foundation.ipynb) |
| 物理モデル誤差の補正 | [残差](../theory/physics_discrepancy.md) | [残差](physics_discrepancy.md) | [93](../../examples/notebooks/93_physics_discrepancy.ipynb) |
| 対称性・共分散 | [カーネル](../theory/physics_kernels.md) | [カーネル](physics_kernels.md) | [94](../../examples/notebooks/94_physics_kernels.ipynb) |
| 微分観測 | [微分](../theory/physics_derivatives.md) | [微分](physics_derivatives.md) | [95](../../examples/notebooks/95_physics_derivatives.ipynb) |
| 方程式・境界・形状 | [演算子](../theory/physics_operators.md) | [演算子](physics_operators.md) | [96](../../examples/notebooks/96_physics_operators.ipynb) |
| パラメータ校正 | [校正](../theory/physics_calibration.md) | [校正](physics_calibration.md) | [97](../../examples/notebooks/97_physics_calibration.ipynb) |
| シミュレーションと実測 | [多忠実度](../theory/physics_multifidelity.md) | [多忠実度](physics_multifidelity.md) | [98](../../examples/notebooks/98_physics_multifidelity.ipynb) |
| 支配方程式発見 | [数式発見](../theory/physics_symbolic.md) | [数式発見](physics_symbolic.md) | [99](../../examples/notebooks/99_physics_symbolic.ipynb) |
| 時系列・データ同化 | [動力学](../theory/physics_temporal.md)・[同化](../theory/physics_data_assimilation.md) | [時系列](physics_temporal.md) | [100](../../examples/notebooks/100_physics_temporal.ipynb) |
| 意思決定・実験計画 | [BO](../theory/01_bayesian_optimization.md)・[AL](../theory/acquisition/09_active_learning.md) | [BO](01_bayesian_optimization.md)・[AL](acquisition/09_active_learning.md)・[Dynamic BO](dynamic_bo.md) | [35](../../examples/notebooks/35_regression_active_learning.ipynb)・[81](../../examples/notebooks/81_dynamic_bo.ipynb) |

比較実験の設計と解釈は [Benchmark](../../benchmarks/README.md) を参照してください。

## このガイドの目的

[Theory](../theory/README.md)の数式・アルゴリズムが、robotorchanのどのクラス・
メソッドによって、どのような処理として実現されるかを解説します。内部構造、処理の流れ、設計判断を説明し、BoTorch・GPyTorchへの委譲と独自の拡張を区別します。使用手順や実行結果を再掲せず、
実装を理解するために必要なソースへ導きます。

| 文書 | 担当する内容 |
| --- | --- |
| Theory | 数学的理論、導出、仮定、アルゴリズム |
| Guide | 理論と実装の対応、内部構造、処理の仕組み、設計判断 |
| Notebooks | 使用方法、実行例、実験、結果の可視化 |
| API Reference | 公開API、引数、戻り値、使用上の契約 |
| Tests | 正当性、回帰、境界条件の検証 |
| Development | 開発記録、監査履歴、Phase管理、CI関連情報 |

## 掲載範囲

各章はTheoryの構成要素、実装クラス・主要メソッド、継承、内部処理、上流への委譲、独自拡張と近似の理由を説明します。データ生成、インスタンス化、fit・予測の呼び出し、描画、
検証コードは再掲しません。既存Notebook・API資料・Testsに対応する内容があれば、その資料へリンクします。実装の理解に必要な実在のソース抜粋は掲載できますが、
コードの掲載は必須ではありません。

開発・監査記録の実ファイルは`.github/project-records/`、保守規則とCIの説明は`docs-internal/maintenance/`に置かれています。
Guide本文へその履歴を取り込みません。

## 最初に読む：モデルから実験候補まで

本ガイドは数学の正本である理論章と並行して読むための技術書です。最初からすべての章を読む必要はありません。まず次の順に進み、各章で、数式に対応する部品と内部の処理経路を確認してください。

1. **観測から予測へ：** [ベイズ最適化](01_bayesian_optimization.md) →[GP](02_gaussian_process.md)で`train_X[n,d]`、
   `train_Y[n,1]`からposteriorを求める実装を追います。
2. **予測から探索優先度へ：** [獲得関数の基礎](04_acquisition_function.md)
   →[Improvement / LogEI](acquisition/02_improvement.md)で、高価な目的関数の観測値と計算上のacquisition scoreを区別します。
3. **探索優先度から候補点へ：** [最適化の基礎](optimization/01_foundations.md)
   →[Gradient-based](optimization/02_gradient_based.md)で`q × d`の候補を生成する数値探索の内部を読みます。
4. **観測更新との接続を読む：**候補を選ぶ部品と、外部実験の観測をモデルへ戻す処理の境界を確認します。実験を含む反復の実行例はNotebookを参照してください。

| 実行上の境界 | 主な入力と出力 | 関連章 |
| --- | --- | --- |
| Model | 観測`[n,d]` → posterior mean/variance | [GP](02_gaussian_process.md) |
| Acquisition | posteriorと候補`[...,q,d]` → utility | [Improvement](acquisition/02_improvement.md) |
| Candidate optimizer | acquisitionとbounds`[2,d]` → 候補`[q,d]` | [Gradient-based][link01] |
| 外部実験 | 候補`[q,d]` → 新しい観測Y | [BOの総論](01_bayesian_optimization.md) |

### 条件に応じて分岐する

- **混合変数：** [Mixedモデル](05_mixed_variables.md)と[Mixed候補最適化](optimization/04_mixed_discrete.md)。
  カテゴリ列の符号化とoptimizerのfixed-feature列挙は別の責務です。
- **制約：** [Constrained acquisition](acquisition/08_constraints.md)と
  [Candidate constraints](optimization/05_constraints.md)。未知の出力Yへの制約と既知の候補Xへの制約を混ぜないでください。
- **バッチ／Lookahead：** [KG](acquisition/06_lookahead.md)と
  [Batch / one-shot](optimization/08_batch_one_shot.md)。Fantasy補助変数を実験候補として扱わないでください。
- **多目的：** [EHVI](acquisition/07_multiobjective.md)と[進化的最適化](optimization/07_evolutionary.md)。
  スカラー獲得関数の最適化とNSGA-IIによるベクトル目的探索は異なります。
- **高次元：** [高次元探索](20_high_dimensional_search.md)と[低次元座標での最適化](optimization/09_high_dimensional.md)。
  元の実験座標Xと内部探索座標Zを区別してください。

これらは実装を読むための経路です。モデルと獲得関数、探索手法の処理を分けて追います。横断的なデータと責務の境界は、
[モデル・獲得関数・最適化の契約](../../docs-internal/contracts/theory-guide/cross-layer-api-contracts.md)
も参照できます。

## 章構成：理論の主要章と実装ガイドの対応

TheoryとGuideは主要章の章番号とファイル名を対応させています。以下の表から、数学的な説明と、その実装を読む章へ進めます。

| 理論の正本 | 実装の解説 |
| --- | --- |
| [01_bayesian_optimization.md][link02] | [Guide][link03] |
| [02_gaussian_process.md][link04] | [Guide][link05] |
| [03_kernel.md][link06] | [Guide][link07] |
| [04_acquisition_function.md][link08] | [Guide][link09] |
| [05_mixed_variables.md][link10] | [Guide][link11] |
| [06_multi_fidelity.md][link12] | [Guide][link13] |
| [07_multitask_multioutput.md][link14] | [Guide][link15] |
| [08_high_dimensional_gp.md][link16] | [Guide][link17] |
| [09_variational_gp.md][link18] | [Guide][link19] |
| [10_preference_learning.md][link20] | [Guide][link21] |
| [11_structured_output.md][link22] | [Guide][link23] |
| [12_hierarchical_contextual_gp.md][link24] | [Guide][link25] |
| [13_model_selection.md][link26] | [Guide][link27] |
| [14_robust_gaussian_process.md][link28] | [Guide][link29] |
| [15_heteroskedastic_noise.md][link30] | [Guide][link31] |
| [16_uncertain_input_gp.md][link32] | [Guide][link33] |
| [17_nonstationary_gp.md][link34] | [Guide][link35] |
| [18_dimensionality_reduction_gp.md][link36] | [Guide][link37] |
| [19_neural_reduction_gp.md][link38] | [Guide][link39] |
| [20_high_dimensional_search.md][link40] | [Guide][link41] |
| [21_advanced_high_dimensional_models.md][link42] | [Guide][link43] |
| [22_expressive_gp.md][link44] | [Guide][link45] |
| [23_non_gp_surrogates.md][link46] | [Guide][link47] |
| [24_classification.md][link48] | [Guide][link49] |
| [25_safe_bayesian_optimization.md](../theory/25_safe_bayesian_optimization.md) | [Safe BOの利用ガイド](../optimization/safe_bayesian_optimization.md) |
| [26_transfer_bayesian_optimization.md](../theory/26_transfer_bayesian_optimization.md) | [Guide](26_transfer_bayesian_optimization.md) |
| [27_combinatorial_bayesian_optimization.md](../theory/27_combinatorial_bayesian_optimization.md) | [Guide](27_combinatorial_bayesian_optimization.md) |
| [28_causal_bayesian_optimization.md](../theory/28_causal_bayesian_optimization.md) | [Guide](28_causal_bayesian_optimization.md) |
| [29_contextual_bayesian_optimization.md](../theory/29_contextual_bayesian_optimization.md) | [Guide](29_contextual_bayesian_optimization.md) |
| [30_multiclass_classification.md](../theory/30_multiclass_classification.md) | [Guide](30_multiclass_classification.md) |
| [31_ordinal_classification.md](../theory/31_ordinal_classification.md) | [Guide](31_ordinal_classification.md) |
| [32_heterogeneous_classification_constraints.md](../theory/32_heterogeneous_classification_constraints.md) | [Guide](32_heterogeneous_classification_constraints.md) |
| [33_decoupled_bayesian_optimization.md](../theory/33_decoupled_bayesian_optimization.md) | [Guide](33_decoupled_bayesian_optimization.md) |
| [34_uncertainty_quantification.md](../theory/34_uncertainty_quantification.md) | [Guide](34_uncertainty_quantification.md) |
| [35_sensitivity_analysis.md](../theory/35_sensitivity_analysis.md) | [Guide](35_sensitivity_analysis.md) |
| [36_uq_active_learning_robust_bo.md](../theory/36_uq_active_learning_robust_bo.md) | [Guide](36_uq_active_learning_robust_bo.md) |
| [37_functional_gp.md](../theory/37_functional_gp.md) | [Guide](37_functional_gp.md) |
| [38_inverse_problems.md](../theory/38_inverse_problems.md) | [Guide](38_inverse_problems.md) |

## 獲得関数：理論13サブ章と1対1対応

| 理論の正本 | 実装の解説 |
| --- | --- |
| [acquisition/01_foundations.md][link50] | [Guide][link51] |
| [acquisition/02_improvement.md][link52] | [Guide][link53] |
| [acquisition/03_confidence_bound.md][link54] | [Guide][link55] |
| [acquisition/04_batch_noisy.md][link56] | [Guide][link57] |
| [acquisition/05_information_theoretic.md][link58] | [Guide][link59] |
| [acquisition/06_lookahead.md][link60] | [Guide][link61] |
| [acquisition/07_multiobjective.md][link62] | [Guide][link63] |
| [acquisition/08_constraints.md][link64] | [Guide][link65] |
| [acquisition/09_active_learning.md][link66] | [Guide][link67] |
| [acquisition/10_level_set.md][link68] | [Guide][link69] |
| [acquisition/11_multifidelity_cost_aware.md][link70] | [Guide][link71] |
| [acquisition/12_selection_guide.md][link72] | [Guide][link73] |
| [13_classification_active_learning.md](../theory/acquisition/13_classification_active_learning.md) | [Guide](acquisition/13_classification_active_learning.md) |

## 獲得関数の最適化：理論12サブ章と1対1対応

| 理論の正本 | 実装の解説 |
| --- | --- |
| [optimization/01_foundations.md][link74] | [Guide][link75] |
| [optimization/02_gradient_based.md][link76] | [Guide][link01] |
| [optimization/03_initialization.md][link77] | [Guide][link78] |
| [optimization/04_mixed_discrete.md][link79] | [Guide][link80] |
| [optimization/05_constraints.md][link81] | [Guide][link82] |
| [optimization/06_derivative_free.md][link83] | [Guide][link84] |
| [optimization/07_evolutionary.md][link85] | [Guide][link86] |
| [optimization/08_batch_one_shot.md][link87] | [Guide][link88] |
| [optimization/09_high_dimensional.md][link89] | [Guide][link90] |
| [optimization/10_trust_region.md][link91] | [Guide][link92] |
| [optimization/11_hybrid.md][link93] | [Guide][link94] |
| [optimization/12_selection_guide.md][link95] | [Guide][link96] |

## 分類を初めて学ぶ方への導線

二値分類の確率モデルを理解するには、
[分類理論](../theory/24_classification.md)から始め、
[分類Guide](24_classification.md)で公開APIと潜在事後の対応を確認し、
[26番Notebook](../../examples/notebooks/26_classification_active_learning.ipynb)で
学習・予測・候補選択の順に実行します。

実務上の入力揺らぎや誤ラベルは
[28番Notebook](../../examples/notebooks/28_classification_robust_uncertain.ipynb)、
確率校正とEnsembleは
[29番Notebook](../../examples/notebooks/29_classification_probability_layers.ipynb)、
各種拡張モデルとq-batchは
[27番Notebook](../../examples/notebooks/27_binary_classification_extensions.ipynb)
を参照します。

獲得関数の数理的な違いは
[分類Active Learning理論](../theory/acquisition/13_classification_active_learning.md)、
実装との対応は
[分類Active Learning Guide](acquisition/13_classification_active_learning.md)
で説明します。

## 各章の執筆契約

1. **Theoryとの対応**：該当する章・節を示し、数式の構成要素を実際のクラス・メソッドへ対応付けます。数式の導出そのものは再掲しません。
2. **内部処理**：クラス構造と継承、主要メソッド、処理順序、データ変換を説明します。対応表だけで終わらず、なぜその構成が必要かを文章でつなぎます。
3. **実装の照合**：現行ソースを読み、実在する識別子とファイルへの参照を示します。公開入口と内部計算を区別し、一般的な手法の知識だけから実装を推測しません。
4. **担当範囲**：上流へのDelegated、既存部品のExtended、独自のImplementedを区別します。近似、制約、非対応の機能は、その設計上の理由とともに必要な範囲で説明します。
5. **コードの選択**：実装の理解に必要な実際のクラス・メソッドや計算処理の抜粋に限ります。コード掲載は必須ではありません。使用例・データ生成・描画・検証コードは本文へ複製しません。
6. **重複の整理**：使用例はNotebook、公開契約はAPIの定義、検証はTestsへ参照を設けます。対応する資料がなければ、必要性を確認せずに新たな資料を複製・追加しません。
7. **説明の整合**：日本語の論理、章間リンク、識別子、数式、行長、空行を確認します。開発記録や監査・CIの履歴は学習本文へ含めません。

## 既存文書との責務境界

使用方法とモデル選択は[モデル文書](../models/README.md)・
[最適化文書](../optimization/README.md)、
実行と可視化は[Notebook一覧](../../examples/README.md)へ進めます。APIの詳細は、各章から参照する公開クラス・関数の定義とdocstringを正本として読みます。

内部構造を横断して読む資料は[Architecture](../../docs-internal/architecture/README.md)、
契約は[Contracts](../../docs-internal/contracts/README.md)にあります。
検証方法は[Verification](../../docs-internal/verification/README.md)、
文書の保守手順は[Maintenance](../../docs-internal/maintenance/README.md)を参照してください。
開発履歴は[Project records](../../.github/project-records/README.md)へ分けます。

## 学習ガイドの完成基準

読者が「Theoryで学んだ数式・アルゴリズムは、どのクラス・メソッドによって、どのような処理として実現されるのか」に答えられることを完成基準とします。使用方法や実行例だけが理解できる状態では、
この目的を満たしません。

各章は、既存の有用な実装説明を再利用しながら、対応付け、処理経路、設計判断を補います。独自実装と委譲の区別、近似や適用上の制約も、実際のソースに即して説明します。

[link01]: optimization/02_gradient_based.md
[link02]: ../theory/01_bayesian_optimization.md
[link03]: 01_bayesian_optimization.md
[link04]: ../theory/02_gaussian_process.md
[link05]: 02_gaussian_process.md
[link06]: ../theory/03_kernel.md
[link07]: 03_kernel.md
[link08]: ../theory/04_acquisition_function.md
[link09]: 04_acquisition_function.md
[link10]: ../theory/05_mixed_variables.md
[link11]: 05_mixed_variables.md
[link12]: ../theory/06_multi_fidelity.md
[link13]: 06_multi_fidelity.md
[link14]: ../theory/07_multitask_multioutput.md
[link15]: 07_multitask_multioutput.md
[link16]: ../theory/08_high_dimensional_gp.md
[link17]: 08_high_dimensional_gp.md
[link18]: ../theory/09_variational_gp.md
[link19]: 09_variational_gp.md
[link20]: ../theory/10_preference_learning.md
[link21]: 10_preference_learning.md
[link22]: ../theory/11_structured_output.md
[link23]: 11_structured_output.md
[link24]: ../theory/12_hierarchical_contextual_gp.md
[link25]: 12_hierarchical_contextual_gp.md
[link26]: ../theory/13_model_selection.md
[link27]: 13_model_selection.md
[link28]: ../theory/14_robust_gaussian_process.md
[link29]: 14_robust_gaussian_process.md
[link30]: ../theory/15_heteroskedastic_noise.md
[link31]: 15_heteroskedastic_noise.md
[link32]: ../theory/16_uncertain_input_gp.md
[link33]: 16_uncertain_input_gp.md
[link34]: ../theory/17_nonstationary_gp.md
[link35]: 17_nonstationary_gp.md
[link36]: ../theory/18_dimensionality_reduction_gp.md
[link37]: 18_dimensionality_reduction_gp.md
[link38]: ../theory/19_neural_reduction_gp.md
[link39]: 19_neural_reduction_gp.md
[link40]: ../theory/20_high_dimensional_search.md
[link41]: 20_high_dimensional_search.md
[link42]: ../theory/21_advanced_high_dimensional_models.md
[link43]: 21_advanced_high_dimensional_models.md
[link44]: ../theory/22_expressive_gp.md
[link45]: 22_expressive_gp.md
[link46]: ../theory/23_non_gp_surrogates.md
[link47]: 23_non_gp_surrogates.md
[link48]: ../theory/24_classification.md
[link49]: 24_classification.md
[link50]: ../theory/acquisition/01_foundations.md
[link51]: acquisition/01_foundations.md
[link52]: ../theory/acquisition/02_improvement.md
[link53]: acquisition/02_improvement.md
[link54]: ../theory/acquisition/03_confidence_bound.md
[link55]: acquisition/03_confidence_bound.md
[link56]: ../theory/acquisition/04_batch_noisy.md
[link57]: acquisition/04_batch_noisy.md
[link58]: ../theory/acquisition/05_information_theoretic.md
[link59]: acquisition/05_information_theoretic.md
[link60]: ../theory/acquisition/06_lookahead.md
[link61]: acquisition/06_lookahead.md
[link62]: ../theory/acquisition/07_multiobjective.md
[link63]: acquisition/07_multiobjective.md
[link64]: ../theory/acquisition/08_constraints.md
[link65]: acquisition/08_constraints.md
[link66]: ../theory/acquisition/09_active_learning.md
[link67]: acquisition/09_active_learning.md
[link68]: ../theory/acquisition/10_level_set.md
[link69]: acquisition/10_level_set.md
[link70]: ../theory/acquisition/11_multifidelity_cost_aware.md
[link71]: acquisition/11_multifidelity_cost_aware.md
[link72]: ../theory/acquisition/12_selection_guide.md
[link73]: acquisition/12_selection_guide.md
[link74]: ../theory/optimization/01_foundations.md
[link75]: optimization/01_foundations.md
[link76]: ../theory/optimization/02_gradient_based.md
[link77]: ../theory/optimization/03_initialization.md
[link78]: optimization/03_initialization.md
[link79]: ../theory/optimization/04_mixed_discrete.md
[link80]: optimization/04_mixed_discrete.md
[link81]: ../theory/optimization/05_constraints.md
[link82]: optimization/05_constraints.md
[link83]: ../theory/optimization/06_derivative_free.md
[link84]: optimization/06_derivative_free.md
[link85]: ../theory/optimization/07_evolutionary.md
[link86]: optimization/07_evolutionary.md
[link87]: ../theory/optimization/08_batch_one_shot.md
[link88]: optimization/08_batch_one_shot.md
[link89]: ../theory/optimization/09_high_dimensional.md
[link90]: optimization/09_high_dimensional.md
[link91]: ../theory/optimization/10_trust_region.md
[link92]: optimization/10_trust_region.md
[link93]: ../theory/optimization/11_hybrid.md
[link94]: optimization/11_hybrid.md
[link95]: ../theory/optimization/12_selection_guide.md
[link96]: optimization/12_selection_guide.md

## 時系列の公開部品と学習経路

`robotorchan.temporal` は時刻・特徴量・確率予測・状態推定の部品を提供します。
モデル本体は `robotorchan.models`、候補の効用は `robotorchan.acquisition`、
候補探索は `robotorchan.optim` に分かれます。以下は時系列部品の定義と実行例を探すための対応表です。

| 役割 | 公開API | 実行例 |
| --- | --- | --- |
| 時間軸・入力整形 | `TimeAxis`、`datetime_seconds`、`dataframe_to_tensors`、`elapsed_lag_features`、`forecast_times`、`lagged_rows`、`observed_rows`、`rolling_origin_splits` | [Notebook 70](../../examples/notebooks/70_temporal_gp.ipynb) |
| 自己回帰・ラグ設計 | `AutoregressiveData`、`autoregressive_features`、`autoregressive_rows`、`elapsed_autoregressive_features`、`elapsed_autoregressive_rows`、`distributed_lag_features`、`score_lag_candidates` | [Notebook 73](../../examples/notebooks/73_gp_narx.ipynb) |
| 成分分解・レジーム | `AdditiveComponentPosterior`、`additive_component_posterior`、`make_temporal_kernel`、`ChangePointKernel`、`ChangeWindowKernel`、`MultiRegimeKernel` | [Notebook 71](../../examples/notebooks/71_additive_temporal_gp.ipynb) |
| 状態空間・粒子フィルタ | `KalmanResult`、`kalman_filter`、`kalman_smoother`、`ParticleFilterResult`、`bootstrap_particle_filter`、`LinearStateSpace`、`matern_state_space` | [Notebook 74](../../examples/notebooks/74_state_space_gp.ipynb) |
| 多出力・時空間 | `make_lmc_kernel`、`SpaceTimeGrid`、`space_time_grid`、`TemporalTaskData`、`asynchronous_task_rows`、`temporal_task_rows`、`coregionalized_state_space`、`multivariate_future_moments`、`multivariate_kalman_filter`、`multivariate_smoothed_moments`、`make_spatiotemporal_kernel` | [Notebook 75](../../examples/notebooks/75_multioutput_spatiotemporal_gp.ipynb) |
| 観測ノイズ・ロバスト推論 | `predicted_replicate_variance`、`replicate_log_variance_data`、`CorrelatedObservationState`、`correlated_observation_state`、`filter_correlated_observations`、`observation_component_moments`、`TemporalReplicateData`、`temporal_replicates`、`RobustKalmanResult`、`robust_kalman_filter`、`scenario_predictive_moments` | [Notebook 76](../../examples/notebooks/76_robust_temporal_gp.ipynb) |
| 逐次更新・ドリフト | `CUSUMState`、`RetrainingPolicy`、`predictive_residuals`、`temporal_forgetting_weights`、`temporal_window_indices`、`elapsed_mean_shift`、`rolling_mean_shift` | [Notebook 78](../../examples/notebooks/78_online_temporal_gp.ipynb) |
| 回帰予測と評価 | `ForecastResult`、`direct_forecast`、`joint_forecast`、`scenario_forecast`、`ForecastMetrics`、`evaluate_forecast`、`recursive_forecast`、`recursive_scenario_forecast`、`RollingForecastResult`、`rolling_forecast_backtest` | [Notebook 79](../../examples/notebooks/79_temporal_forecasting.ipynb) |
| 分類予測・校正 | `TemporalCalibrationResult`、`rolling_temperature_calibration`、`ClassificationForecastResult`、`classification_forecast`、`TemporalClassificationMetrics`、`evaluate_classification_forecast`、`multitask_classification_forecast`、`OnlineClassificationResult`、`prequential_classification`、`recursive_classification_forecast`、`recursive_scenario_classification_forecast`、`scenario_classification_forecast`、`RollingClassificationResult`、`rolling_classification_backtest` | [Notebook 80](../../examples/notebooks/80_temporal_classification.ipynb) |
| 動的意思決定の履歴 | `DynamicHistory`、`select_dynamic_history`、`DynamicRegret`、`dynamic_regret` | [Notebook 81](../../examples/notebooks/81_dynamic_bo.ipynb) |

非定常カーネルは [Notebook 72](../../examples/notebooks/72_temporal_regimes.ipynb)、
計算効率の比較は [Notebook 77](../../examples/notebooks/77_scalable_temporal_gp.ipynb) も参照してください。
時間軸の整形と将来予測、観測更新と平滑化、予測誤差評価と意思決定は別の処理です。
各関数の引数・戻り値の詳細は [公開定義](../../src/robotorchan/temporal/__init__.py) から定義元を参照します。

## オンライン時系列GP

[オンラインGP・忘却・適応的再学習](temporal_online_gp.md)：モデル選択、逐次推論、重み付き学習、ドリフト診断、部分観測、BO・AL、性能評価。対応する[理論](../theory/temporal_online_gp.md)と[Notebook 78](../../examples/notebooks/78_online_temporal_gp.ipynb)も参照してください。

## 時系列予測

[時系列予測の実装ガイド](temporal_forecasting.md)：予測方式、Tensor契約、シナリオ、評価、長期予測。対応する[理論](../theory/temporal_forecasting.md)と[Notebook 79](../../examples/notebooks/79_temporal_forecasting.ipynb)を参照してください。

[時系列分類の実装ガイド](temporal_classification.md)：分類確率・再帰・MultiTask・校正・適応的再学習・BO/AL。対応する[理論](../theory/temporal_classification.md)と[Notebook 80](../../examples/notebooks/80_temporal_classification.ipynb)を参照してください。
- [Dynamic Bayesian Optimization](dynamic_bo.md)
- [Temporal Active Learning](temporal_active_learning.md)
- [動的多目的・制約付きBO](temporal_multiobjective.md)
