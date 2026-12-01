# ベンチマークNotebook

問題・評価予算を固定し、複数の手法を比較する実行例です。番号付きのNotebookは既存の番号とファイル名を使います。ライブラリ横断の比較Notebookは、保存済みの試行から図表を再集計します。

| Notebook | 内容 |
| --- | --- |
| [ライブラリ横断比較](cross_library_comparison.ipynb) | 合成BO、能動学習、実用問題の公開結果を読み、曲線と対応差を再生成 |
| [54 高次元BO](54_high_dimensional_bo_benchmark.ipynb) | 低次元化手法と高次元探索の比較 |
| [55 異種出力を含むBO](55_heterogeneous_bo_benchmark.ipynb) | 合成問題での実行可能性と多目的比較 |
| [56 TuRBO-m](56_turbo_multi_benchmark.ipynb) | 複数の信頼領域を用いた探索の比較 |
| [57 Safe BO](57_safe_bo_benchmark.ipynb) | 安全制約の評価と安全な候補選択の比較 |
| [59 Causal BO](59_causal_bo_benchmark.ipynb) | 既知の因果グラフを使う介入探索の比較 |
| [64 StudyとFactory](64_unified_study_benchmark.ipynb) | 候補提案、評価登録、履歴再開の共通条件での比較 |
| [69 部分観測BO](69_decoupled_bo_benchmark.ipynb) | 測定項目ごとの費用を揃えた統計比較 |

Notebookを選んで実行する場合は、リポジトリのルートで次を実行します。依存環境は[Examples](../../README.md)と[ライブラリ比較の再現手順](../../../docs/benchmarks/cross_library/reproduction.md)を参照してください。

```sh
python examples/run_notebooks.py --only cross_library_comparison.ipynb
python examples/run_notebooks.py --only 55_heterogeneous_bo_benchmark.ipynb
```

ベンチマークの実行コードは[benchmarks](../../../benchmarks/README.md)、ライブラリ比較の設定と保存結果は[cross_library](../../../benchmarks/cross_library/README.md)にあります。
