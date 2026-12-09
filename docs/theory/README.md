# ベイズ最適化と予測モデルの理論

確率モデル、統計的仮定、数式と導出、意思決定と最適化の原理を学ぶための理論資料です。各章は特定ライブラリの実装・対応状況から独立して読みます。

## 章の一覧

- [1. ベイズ最適化とは](01_bayesian_optimization.md)
- [2. Gaussian Process](02_gaussian_process.md)
- [3. Kernel](03_kernel.md)
- [4. Acquisition Function](04_acquisition_function.md)
- [5. ガウス過程における混合変数](05_mixed_variables.md)
- [6. Multi-Fidelity](06_multi_fidelity.md)
- [7. マルチタスク・多出力ガウス過程](07_multitask_multioutput.md)
- [8. High-dimensional Gaussian Process](08_high_dimensional_gp.md)
- [9. Variational Gaussian Process](09_variational_gp.md)
- [10. Preference Learning](10_preference_learning.md)
- [11. Structured Output GP](11_structured_output.md)
- [12. 階層・異種マルチタスク・文脈ガウス過程](12_hierarchical_contextual_gp.md)
- [13. Model Selection](13_model_selection.md)
- [14. Robust Gaussian Process](14_robust_gaussian_process.md)
- [15. Heteroskedastic / Replicate Noise](15_heteroskedastic_noise.md)
- [16. Uncertain-input Gaussian Process](16_uncertain_input_gp.md)
- [17. 非定常ガウス過程](17_nonstationary_gp.md)
- [18. ガウス過程モデルの次元削減](18_dimensionality_reduction_gp.md)
- [19. Neural Representation Learning for Gaussian Processes](19_neural_reduction_gp.md)
- [20. High-dimensional Search Strategies](20_high_dimensional_search.md)
- [21. Advanced High-dimensional Gaussian Process Models](21_advanced_high_dimensional_models.md)
- [22. Expressive Gaussian Process Models](22_expressive_gp.md)
- [23. Non-GP Surrogates for Bayesian Optimization](23_non_gp_surrogates.md)
- [24. ガウス過程による二値分類](24_classification.md)
- [25. Safe Bayesian Optimization](25_safe_bayesian_optimization.md)
- [26. Transfer Bayesian Optimization](26_transfer_bayesian_optimization.md)
- [27. 組合せベイズ最適化](27_combinatorial_bayesian_optimization.md)
- [28. 因果ベイズ最適化（Causal BO）](28_causal_bayesian_optimization.md)
- [29. Contextual Bayesian Optimization（文脈付きBO）](29_contextual_bayesian_optimization.md)
- [30. マルチクラスGP分類](30_multiclass_classification.md)
- [31. 順序GP分類](31_ordinal_classification.md)
- [32. 異種モデルによる分類制約付きベイズ最適化](32_heterogeneous_classification_constraints.md)
- [33. Decoupled Bayesian Optimization](33_decoupled_bayesian_optimization.md)
### 時系列の予測・学習・意思決定

時間依存の確率分布を推定する問題、観測到着時にモデルを更新する問題、変化する目的関数に対して意思決定する問題を区別して学びます。

- [オンラインGP・忘却・適応的再学習](temporal_online_gp.md)
- [時系列の確率的予測](temporal_forecasting.md)
- [時系列分類の確率的予測と意思決定](temporal_classification.md)
- [Dynamic Bayesian Optimization](dynamic_bo.md)
- [Temporal Active Learning](temporal_active_learning.md)
- [時間制約下の分離評価・多忠実度・異種観測の意思決定](temporal_decoupled_decision.md)
### 獲得関数・候補最適化

- [獲得関数の詳細理論](acquisition/README.md)
- [候補最適化の詳細理論](optimization/README.md)

数式の前提・適用範囲と参考文献を各章で確認してください。理論上定義できることと、数値近似の精度・計算可能性は区別します。
