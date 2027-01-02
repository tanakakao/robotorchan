# Study の最適化実行制御

## 1. 定義と理論

完了観測を D_n = {(x_i, y_i)} とし、最大化座標 z_i = s y_i
（最大化では s=1、最小化では s=-1）を用いる。
候補は現在のモデルと獲得関数 a_n に対して argmax a_n(X | D_n) を
近似的に解いて生成する。固定スケジュールは完了観測数に応じて部品を選び、
適応ルールは観測・モデル・q に依存して獲得関数を選ぶ。
複数の適応ルールは先頭の一致を優先する。

UCB は平均と標準偏差の加重和による探索・活用の調整、
EI は現在の最良値に対する正の改善量の期待値である。
q 版は同時候補の結合 posterior を利用する。
切り替えが固定手法より優れるという一般保証はない。

## 2. 再学習と停止

refit_interval は対応する静的 exact GP のハイパーパラメータ再推定間隔を制御する。
間隔内では固定パラメータで追加観測に条件付ける。
モデル切り替え、時刻付き観測、非対応モデルなどでは再学習する。
条件付き更新と全データでのハイパーパラメータ再推定は同じ操作ではない。

TargetStopping は最良観測が目標に達したか判定する。
PatienceStopping は min_delta を超える改善がない完了観測数を数える。
ノイズ下の観測最良値は潜在関数の最良値を保証しない。
timeout と stop() は協調的停止であり、実行中の評価を中断しない。
q は共同候補生成数であり、objective の並列実行を意味しない。
停止条件が成立しても現在のバッチを完了する。

## 3. 実装

```python
from botorch.acquisition import qUpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement
from robotorchan.study import AcquisitionStage, PatienceStopping, create_study

study = create_study(
    search_space={"x": (0.0, 1.0)},
    acquisition_schedule=[
        AcquisitionStage(0, qUpperConfidenceBound, {"beta": 2.0}),
        AcquisitionStage(10, qLogExpectedImprovement),
    ],
    refit_interval=3,
)
study.optimize(
    lambda trial: -((trial.params["x"] - 0.37) ** 2),
    n_trials=20,
    q=2,
    stopping=[PatienceStopping(8, min_delta=0.0001)],
)
```

ModelStage / OptimizerStage も対応する固定スケジュールに指定できる。
AcquisitionSchedule / ModelSchedule / OptimizerSchedule の明示的な構築も可能。
AdaptiveAcquisitionRule は StagnationCondition または独自述語を受け付ける。
AdaptiveAcquisitionSchedule の明示的な構築とルールのリスト指定の両方に対応する。
現時点の適応ルールは獲得関数を対象とする。
スケジュールはスカラー Study 向けであり、任意の関数やモデル状態を履歴に保存しない。

## 4. BO反復回数と実験予算

Studyでは1つのTrialが1候補の観測に対応します。初期観測の目標数と、
モデルを使って次の候補を選ぶ反復回数は別々に扱います。
既に完了している観測がある場合、初期観測は不足している分だけ追加します。

| 引数 | 指定先 | 意味 |
| --- | --- | --- |
| `n_initial_trials` | `create_study` | 初期完了観測の目標数。0以上 |
| `initial_trials` | `create_study` | 復元するTrial履歴 |
| `n_trials` | `study.optimize` | 今回のモデルベース反復の上限。0なら初期化のみ |
| `q` | `study.optimize` / `ask_batch` | 1回に提案する候補数 |
| `max_evaluations` | `study.optimize` | 今回の評価試行数の上限（初期・失敗を含む） |

探索空間・モデル・獲得関数・optimizer・スケジュール・再学習間隔・seedは
Studyの構成に属します。一方、目的関数・反復数・q・実験予算・timeout・
停止条件・callbacks・catchは実行ごとに変更できるようにします。
手動の `ask_batch(q)` は引き続き指定数の候補を返し、
`optimize` の実験予算は手動のask/tellには適用しません。

新規Studyで `n_initial_trials=5` の場合（全評価が成功し、早期停止なし）:

| 呼び出し | 初期評価 | モデルベース評価 | 合計 |
| --- | ---: | ---: | ---: |
| `optimize(objective, n_trials=10, q=3)` | 5 | 30 | 35 |
| `optimize(objective, n_trials=10, q=3, max_evaluations=20)` | 5 | 15 | 20 |
| `optimize(objective, max_evaluations=10, q=3)` | 5 | 5 | 10 |
| `optimize(objective, n_trials=0)` | 5 | 0 | 5 |

初期フェーズでは不足数を超えて候補を生成しません。例えば初期5点・q=3なら
3点と2点のバッチで初期化し、その後は3点ずつモデルベースで提案します。
実験予算が残り2点なら、最後のバッチはq=2として提案します。
候補間制約や獲得関数は縮小後のqにも対応している必要があります。

`max_evaluations` はStudy全体の生涯上限ではなく、呼び出しごとの上限です。
`n_trials` または `max_evaluations` の少なくとも一方を指定します。
`max_evaluations=0` は評価しません。両方を指定した場合は先に達した上限で終了し、
同時に達した場合は `stop_reason="max_evaluations"` になります。

初期目標は完了観測数で判定し、失敗Trialは観測数には含めません。
予算があればその範囲で不足分を再試行します。予算を指定せず、捕捉した失敗によって
初期観測が不足した場合は、呼び出し開始時の不足数まで評価して
`stop_reason="initialization_incomplete"` で終了します。無制限の再試行を避けるためです。
次の呼び出しで初期化を再開できます。モデルベース反復中の捕捉された失敗も予算を消費します。
`n_initial_trials=0` でモデルベース提案を行う場合は、事前に少なくとも1つの
完了観測が必要です（モデルによってはさらに多くの観測を必要とします）。

**旧コードからの移行:** 以前は `n_trials` が初期値を含む総評価数でした。
同じ評価数の上限を維持するには `max_evaluations` に置き換えてください。
初期化とモデルベース反復の境界でバッチを分けるため、旧版と候補系列が
完全一致するとは限りません。

## 5. 評価

既知の最大値 f* に対する単純 regret は f* - max_i f(x_i) と定義する。
評価回数と wall-clock 時間は別々に比較する。
早期終了は同一上限予算で比較するが、実際の評価回数は異なる。
複数 seed の対応比較を行い、単一問題の結果を一般化しない。

実行例は [Study Notebook](../../benchmarks/notebooks/unified_study.ipynb)、
比較は [benchmark script](../../benchmarks/advanced_bo/study_optimization_control.py) を参照。
履歴描画は [可視化ガイド](visualization.md) を参照。

## 6. CI 予備評価の実測結果

[CI run 53260238862](https://github.com/tanakakao/robotorchan/actions/runs/53260238862)
（commit `b4bff24`、CPU 1 thread、seed 0/1/2、上限12評価）。

| Method | Mean simple regret | Mean seconds | Mean evaluations |
| --- | ---: | ---: | ---: |
| baseline | 0.020569 | 0.760 | 12 |
| fixed | 0.020584 | 0.649 | 12 |
| adaptive | 0.006453 | 0.643 | 12 |
| refit | 0.021174 | 0.426 | 12 |
| early_stop | 0.020796 | 0.539 | 10.33 |

適応スケジュールは seed 1 の regret を改善したが、他の2 seed では baseline と同じだった。
再学習間隔3は平均実行時間を短縮した一方、seed 2 の regret は悪化した。
早期終了は3 seed 中2 seed で目標に達し、合計5評価を削減した。
固定スケジュールの一貫した優位性は確認できない。
実行順序によるウォームアップ等の影響を含むため、時間差は参考値とする。
3 seed・単一目的関数の予備評価であり、統計的優越性を主張しない。
同じ CI run で unified_study.ipynb の個別実行も成功した。
