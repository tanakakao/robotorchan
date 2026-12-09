# Model guides

このディレクトリは、robotorchan の public model を問題設定・モデルファミリー単位で説明する利用者向け詳細ガイドです。
`docs/models.md` は全体索引と共通APIの入口、このディレクトリは family 固有の用途・仮定・制約・variant 差分の source of truth とします。

[Getting Started のモデル選択](../getting_started/model_selection.md) で候補を絞り、このディレクトリで個別モデルの違いを確認し、[Theory](../theory/README.md) で統計的仮定を確認してください。

## ファミリー

| ガイド | 主な対象 |
|---|---|
| [Classification](classification.md) | Binary GP分類、分類予測、不確実性、Active Learning |
| [Standard / Fidelity / Variational](standard.md) | 標準回帰、Mixed、Multi-Fidelity、大規模データ |
| [Multi-task / Multi-output](multitask_multioutput.md) | task共有、block design、独立出力、heterogeneous task |
| [High-dimensional](high_dimensional.md) | SAAS、MAP-SAAS、additive、ALEBO |
| [Reduced](reduced.md) | PCA、PLS、Random Projection、AE/VAE、Joint、Mixed、Multi-task |
| [Robust / Noise](robust_noise.md) | outlier、heavy tail、heteroskedastic、replicate noise、nonstationary |
| [Input uncertainty](uncertain_input.md) | continuous / categorical input uncertainty |
| [Structured output](structured_output.md) | HigherOrder、LatentKronecker |
| [Hierarchical / Contextual](hierarchical_contextual.md) | conditional space、heterogeneous task、context |
| [Preference](preference.md) | pairwise preference learning |
| [Expressive GP](expressive.md) | DKL、DeepGP、NNGP、Spectral Mixture |
| [Non-GP surrogates](non_gp.md) | Random Forest、Extra Trees、Gradient Boosting、NGBoost |

## 実装済みモデルの詳細ガイド\n\nモデルファミリーの説明から、具体的な入力条件・学習方法・posteriorの契約を\n確認する場合は以下を参照してください。\n\n- [DeepGP](deep_gp.md): SingleTask、Mixed、MultiTaskとvariational training\n- [Student-t GP](student_t_gp.md): SingleTask、Mixed、MultiTaskのheavy-tailed likelihood\n- [Nonstationary GP](nonstationary_gp.md): Gibbs kernelとlocal lengthscale、Mixed、MultiTask\n\n## 共通規約

多くの supervised wrapper は raw training data、`supports_mll`、`make_mll()` を共通化します。\nただし、Variational GP、DeepGP、Student-t GP、Fully Bayesian SAAS、Pairwise GP などは\n学習契約が異なります。`make_mll()` が利用可能であることとExact Gaussian MLLで\n学習できることは同義ではありません。モデル固有の契約を優先してください。

この再編ではファイル数削減を目的にせず、public model の用途・仮定・制約・関連する Theory / Notebook への到達性を維持します。機械可読な対応表は [model_coverage.json](../model_coverage.json) です。
この対応表の対象は `MODEL_REGISTRY` であり、Factoryで生成できるすべての専用モデル・Builderを列挙するものではありません。生成可能な名前は `list_models()` と `list_model_builders()` で確認し、静的な互換性判定とは区別してください。

## 時系列モデル・推論の選択

時間依存モデルは既存の標準GP・多出力GP・変分GPと時間カーネルを組み合わせる方法、および専用の推論契約を持つモデルに分けます。問題設定からの選択は[Model selection](../getting_started/model_selection.md)を参照してください。

| モデル・構成 | 実装・利用の入口 |
| --- | --- |
| 時間カーネル、加法分解、変化点 | [時系列GP Notebook 70](../../examples/notebooks/70_temporal_gp.ipynb)、[成分分解 Notebook 71](../../examples/notebooks/71_additive_temporal_gp.ipynb)、[非定常 Notebook 72](../../examples/notebooks/72_temporal_regimes.ipynb) |
| GP-NAR / GP-NARX（履歴特徴量と既存GP） | [自己回帰 Notebook 73](../../examples/notebooks/73_gp_narx.ipynb) |
| StateSpaceMaternGP、GPStateSpaceModel | [状態空間 Notebook 74](../../examples/notebooks/74_state_space_gp.ipynb)、[時系列予測Guide](../guide/temporal_forecasting.md) |
| MultiOutputStateSpaceMaternGP、LongFormatMultiOutputGP | [多出力・時空間 Notebook 75](../../examples/notebooks/75_multioutput_spatiotemporal_gp.ipynb) |
| ColoredNoiseStateSpaceGP、MultiOutputColoredNoiseStateSpaceGP、CensoredSingleTaskGP | [ロバスト時系列 Notebook 76](../../examples/notebooks/76_robust_temporal_gp.ipynb) |
| SKI、SVGP、Local GP | [大規模GP Notebook 77](../../examples/notebooks/77_scalable_temporal_gp.ipynb) |
| StreamingVariationalGP、Weighted GP | [オンラインGP Guide](../guide/temporal_online_gp.md)、[Notebook 78](../../examples/notebooks/78_online_temporal_gp.ipynb) |
| 時系列分類GP | [時系列分類Guide](../guide/temporal_classification.md)、[Notebook 80](../../examples/notebooks/80_temporal_classification.ipynb) |

専用モデルのfit・posterior・逐次更新の契約は各クラスに従います。状態空間モデルやStreaming GPに標準Exact GPのMLL学習を一律に適用しません。クラスと履歴依存Builderの使い分けは[共通Factory](../capability_workflow.md)と[Notebook 91](../../examples/notebooks/91_temporal_factory.ipynb)で確認できます。

## Theory との責務分離

このディレクトリでは public model の選択・利用に必要な情報を優先します。数式や推論原理を省略するのではなく、詳細な導出や一般理論は対応する [Theory](../theory/README.md) へ集約し、モデルガイドから必ず到達できるようにします。

各モデルファミリーでは、少なくとも「用途」「主要な統計的仮定」「入力・出力契約」「学習方法」「適用上の制約」「関連する Mixed / MultiTask / reduced variant」「Theory」「Notebook」を追跡可能にします。
