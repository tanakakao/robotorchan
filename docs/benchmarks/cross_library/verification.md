# ライブラリ比較の最終検証 / Final verification

検証の起点はPhase 11を統合した `857e66eba7175cc477bc8bc795b6d02d48207b69`。公開用の入口は[日本語レポート](README.md)、[English report](report_en.md)、[再現手順](reproduction.md)。元データ、シード、版、予算は各キャンペーンのマニフェストに記録しています。

| 確認対象 | 結果と範囲 |
| --- | --- |
| Phase 4の試行結果 | 69設定・1,725予定試行のうち、成功1,699、記録済み失敗2、結果記録前のタイムアウト24。指標がある試行数と完走率の分母は[試行台帳](../../../benchmarks/cross_library/results/optimization/trial-outcomes.csv)と集計表で確認できる |
| 小規模なオンライン再実行 | Branin Mode BをBoTorch・robotorchan、シード100・101で実行。4試行が完走し、両シードの候補履歴とリグレット曲線が手法間で一致 |
| 実用比較の再集計 | 元データ8ファイルのSHA-256をマニフェストと照合。[事例台帳](../../../benchmarks/cross_library/results/case_studies/case-inventory.csv)は10事例・11設定、1,125完走、失敗0、警告付き243 |
| Notebook | 80本のスキーマと実行区分を確認。移動した[ベンチマークNotebook](../../../examples/notebooks/benchmarks/README.md)8本は各ファイルのあるディレクトリから全コードセルを実行。通常のJupyterカーネルによる検査はCIの実行区分に従う |
| 文書と出典 | レポート、Notebook、実行コマンド、ローカルリンクを照合。出典、依存バージョン、データの利用条件は[再現手順](reproduction.md)から各レポートを参照 |

## アーカイブの再集計範囲

Phase 9の5つの結果ディレクトリを、それぞれ既存の分析スクリプトに渡しました。チェックサムを照合した元データと公開済みの試行ログから再集計した結果、各ディレクトリの `summary.csv`、`paired.csv`、`curves.csv` の計15ファイルが公開済みの内容とバイト単位で一致しました。台帳もバイト単位で一致しました。

検証は保存結果の再集計と小規模再実行を組み合わせています。公開済みの全試行を最新環境で新規に学習し直す場合は、[元の比較実験](reproduction.md)のマニフェストと依存ロックを使用してください。数値上の警告、選好GPの学習失敗、制約探索の限界は[比較総括](../../../benchmarks/cross_library/results/findings_and_validation/README.md)に記録されています。

The verification covers archived result integrity, a fresh two-seed matched Branin run, and notebook execution from the new directory. The original campaign manifests remain the basis for a full rerun. Runtime warnings and limitations are documented with the corresponding results.

## Archive migration integrity / 保存結果の移行検証

The 193 non-Markdown artifacts in the original result directories at `1bb16af9b26fc0059f593c374d3d4c12dfb0a8c8` match the canonical results at `a4921a3b647898073a6263c06ccdfc0f4d689c18` as a multiset of Git blob SHA-1 identities. The [archive baseline](../../../benchmarks/cross_library/common/archive_baseline.json) records their paths, sizes and hashes. CI checks the preserved bytes and ensures legacy result directories contain only Markdown navigation. This check does not rerun the published numerical experiments.
