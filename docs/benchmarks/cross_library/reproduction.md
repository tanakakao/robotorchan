# ライブラリ比較の再現手順 / Reproduction guide

[日本語レポート](README.md) · [English report](report_en.md) · [最終検証 / Final verification](verification.md)

比較の目的に応じて、保存結果の再集計、小規模な再実行、元のキャンペーンの再実行を選びます。Use the notebook to inspect archived results, the two-seed campaign to verify the execution path, or the original campaign instructions to reproduce a full experiment.

## 1. 保存結果から図表を再生成 / Rebuild figures from archived results

リポジトリのルートで実行します。Run from the repository root. The notebook uses archived CSV and JSONL files and does not download datasets or run GP fitting.

```sh
python -m pip install nbclient nbformat ipykernel pandas matplotlib
jupyter execute benchmarks/notebooks/cross_library_comparison.ipynb --timeout=60
```

JupyterLabで開く場合は[比較Notebook](../../../benchmarks/notebooks/cross_library_comparison.ipynb)を上から実行します。Braninの曲線、能動学習の対応区間、鋼板の平均差、チタン合金の費用別曲線を生成します。鋼板の平均差と比較組数は試行ログから再集計し、保存値と照合します。95%区間は保存済み集計を使用します。

The notebook also regenerates the practical-case inventory and compares it with the archived CSV. Run the following standalone check with Python alone.

```sh
python -m benchmarks.cross_library.case_studies.case_study_inventory
```

The inventory reconciles planned seeds, trial status, final budgets, and summary counts. To validate observations against source measurements, use the individual campaign analyzers.

## 2. 小規模な実験を回す / Run a two-seed matched campaign

[固定CPU環境](../../../benchmarks/cross_library/README.md#reproduce-the-smoke-run)を準備します。The reference environment uses CPython 3.12 on Linux x86_64 and hash-pinned packages. The run below uses the checkout's code. For a historical comparison, use the source revision in that campaign's manifest.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.cross_library.optimization.campaign \
  --problems branin --libraries botorch robotorchan --modes B \
  --seeds 100 101 --workers 1 --output-dir results/cross-library-branin
python -m benchmarks.cross_library.optimization.analyze results/cross-library-branin/results.jsonl \
  --manifest results/cross-library-branin/manifest.json \
  --output-dir results/cross-library-branin-report --plots
```

出力先は未使用のディレクトリを指定します。Look for four run records in the JSONL, a job record for each scheduled trial, and the reports under the second output directory. The final paired contrast uses the common successful seeds with available metrics. Use the two-seed result as an execution check. The published optimization comparison uses 25 seeds per configuration.

## 3. 元の比較実験 / Original campaigns

| 対象 / Scope | 再実行先 / Instructions | 確認対象 / What to check |
| --- | --- | --- |
| 基本・多目的・制約付きBO / Standard BO | [Optimization](../../../benchmarks/cross_library/results/optimization/README.md) | `manifest.json`、Mode A/B/C、試行結果とタイムアウト / trial outcomes and timeouts |
| モデル・Optimizer / Standalone model and optimizer | [Surrogates](../../../benchmarks/cross_library/results/surrogates/README.md) / [Acquisition optimizers](../../../benchmarks/cross_library/results/acquisition_optimizers/README.md) | 学習とテストの分割、固定獲得関数、評価回数 / splits, fixed acquisitions, evaluation counts |
| 高度なBO / Advanced BO | [Advanced BO](../../../benchmarks/cross_library/results/advanced_bo/README.md) | キャンペーン別の環境、費用・制約・探索条件 / environment and policy-specific budgets |
| 能動学習 / Active learning | [Active learning](../../../benchmarks/cross_library/results/active_learning/README.md#artifacts-and-reproduction) | ラベル予算、評価集合、分類指標、専門ライブラリ用ロック / label budgets, test sets, specialist lock |
| APIと実験管理 / API and workflows | [Workflows](../../../benchmarks/cross_library/results/workflows/README.md) | 個別操作の実行結果と保存範囲 / execution evidence and state restored |
| 実用データ / Practical datasets | [Case studies](../../../benchmarks/cross_library/results/case_studies/overview.md) | 元データの引用とSHA-256、候補抽出、費用の仮定 / citations, checksums, filtering, cost assumptions |

各実験のマニフェストでソースのコミット、ライブラリ版、シード、評価予算を確認します。データの著者、配布元、利用条件は各実用比較のレポートに記録しています。数値指標の定義は[Metrics](../metrics.md)、シード対応の区間は[Multi-seed statistics](../multiseed_statistics.md)を参照してください。

A seed can complete the loop without yielding a feasible solution. Read planned trials, completed trials, available metrics, paired sample counts, and timeout records separately. Keep the archived files as the reference when rerunning with a different dependency set or environment.
