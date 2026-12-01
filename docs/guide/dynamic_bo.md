# Dynamic BO 実装ガイド

[理論](../theory/dynamic_bo.md) / [Notebook 81](../../examples/notebooks/81_dynamic_bo.ipynb)

## 1. 入力と時刻の準備

以下は時間を第0列、連続操作を第1列とする最大化問題である。時間は全期間で共通の単位に変換する。各ラウンドで時間を再正規化すると半減期や時間長さ尺度の意味が変わるため避ける。

```python
import torch
from robotorchan.optim import run_dynamic_bo

dtype = torch.double
t = torch.linspace(0, 0.3, 8, dtype=dtype)
x = torch.linspace(0, 1, 8, dtype=dtype)
X = torch.stack((t, x), dim=-1)
bounds = X.new_tensor([[0, 0], [1, 1]])

def objective(X):
    optimum = 0.5 + 0.35 * torch.sin(6 * X[..., 0])
    return -(X[..., 1:2] - optimum.unsqueeze(-1)).square()

Y = objective(X)
times = X.new_tensor([0.4, 0.5, 0.6, 0.7])
```

## 2. 下層 API：モデル、獲得関数、候補提案

```python
from robotorchan.models.temporal.dynamic import make_dynamic_gp
from robotorchan.acquisition.dynamic import make_dynamic_acquisition
from robotorchan.optim import optimize_acqf_at_time

model = make_dynamic_gp(X, Y, decision_time=0.4, time_lengthscale=0.2)
model.fit(optimizer_kwargs={"options": {"maxiter": 20}})
model.eval()
acq = make_dynamic_acquisition(model, method="ucb", beta=2.0)
candidate, value = optimize_acqf_at_time(
    acq, bounds, decision_time=0.4, target_time=0.5,
    optimizer="sobol", raw_samples=64, seed=0,
)
print(candidate, value)
```

候補は全入力座標を含む。第0列は0.5に固定され、第1列のみ探索される。EI を使う場合は同時刻の reference_X または明示した best_f を指定する。q>1 では共同獲得関数を用いる。TS は select_dynamic_thompson_candidates で有限候補集合から選択する。

## 3. 逐次ループと遅延

```python
result = run_dynamic_bo(
    X, Y, bounds, times, times, objective,
    available_times=times + 0.15,
    method="ei", retention="window", window_size=12,
    q=2, num_candidates=64, fit_steps=10, seed=7,
)
print(result.candidates.shape, result.training_counts)
```

candidates は (rounds, q, d)、outcomes は (rounds, q, 1) のテンソル。training_counts は各ラウンドでモデルに渡された観測数、actions は保持方針、drift_scores は CUSUM の診断値を表す。available_times は評価時刻以降でなければならない。コールバックはシミュレーション用であり、実機への非同期ジョブ投入は行わない。

## 4. 設定の選び方

| 引数 | 意味・注意 |
|---|---|
| method | ucb / ei / ts / kg |
| retention | full / window / discount / restart / adaptive |
| window_size | 最新観測の件数。ラウンド数ではない |
| half_life | 時刻と同じ単位。小さいほど忘却が強い |
| restart_interval | ラウンド単位の再起動間隔 |
| noise_variance | 物理観測ノイズの分散。標準偏差ではない |
| time_lengthscale | 時間カーネルの初期長さ尺度 |
| num_candidates | 有限候補集合・探索予算 |
| fit_steps | GP fit の最大反復数 |
| maximize | False で最小化 |
| seed | 候補サンプリングとループの乱数 |

初めは full と window を比較し、急変時の追従性と安定性を確認する。discount は古いデータを削除しないため、計算量削減目的なら window を検討する。adaptive の閾値は正常時の残差を用いて調整する。

## 5. Mixed・入力制約・Trust Region

MixedVariableSpace と CandidateConstraints は既存の最適化契約を利用する。時間と context_indices は固定し、整数・カテゴリは離散候補から選択する。Trust Region の dim は連続操作次元だけを数える。

```python
from robotorchan.optim import TuRBOState

local = run_dynamic_bo(
    X, Y, bounds, times, times, objective,
    method="ucb", q=2,
    trust_region=TuRBOState(dim=1, batch_size=2, length=0.4),
)
print(local.trust_region_lengths, local.trust_region_centers)
```

領域の長さは正規化された探索範囲に対する比率。点間制約は Trust Region、TS、EI/KG の参照集合構築では未対応である。実行可能な有限候補が見つからない場合はエラーになるため、候補予算や制約の表現を確認する。

## 6. Forecast-aware BO

第2列を外生環境条件とする場合、context_indices=(2,) とし、contexts は (rounds, 1)、forecast_scenarios は (rounds, scenarios, 1)、forecast_weights は (rounds, scenarios) とする。各シナリオで同じ操作を評価し、重み付き効用を最大化する。method は ucb または ei。重みを省略すると等重み。実評価条件と全シナリオの入力制約を満たす必要がある。

予測値を実測値で置き換えて事後的に評価すると情報漏洩になる。シミュレーションでは contexts を既知の実評価入力として渡すため、未知の実現値を完全に隠した運用シミュレータではない。Forecast EI は実評価条件で構成した共通基準を使用する。

## 7. Dynamic KG

method="kg" とし、lookahead_times に将来判断時刻、lookahead_contexts にその外生条件を渡す。将来時刻は評価より後、かつ観測到着以降であることが必要。num_fantasies を増やすと計算量が増える。有限の将来参照集合に対する一段先の情報価値であり、将来の状態遷移を操作する MPC とは異なる。

## 8. 評価とトラブルシューティング

同時刻の真の最適値と比較する dynamic_regret を使用する。ノイズ付き観測値をそのまま oracle と比較しない。Tracking error は操作座標の距離で計算する。Notebook 81 では静的 GP と時変 GP、履歴保持方法を同じ初期データと評価予算で比較する。

- 時刻エラー：decision <= target <= availability を確認する。
- Mixed エラー：固定カテゴリが許容値集合に含まれるか確認する。
- 実行可能点なし：制約、固定条件、有限候補予算を確認する。
- 追従不足：時間尺度、半減期、window_size、観測遅延を確認する。
- 数値不安定：重複点、ノイズ分散、入力スケールを確認する。

獲得関数は専用サブモジュールから公開する。汎用 Acquisition Factory / Study との統合はこの API の利用に必須ではない。
