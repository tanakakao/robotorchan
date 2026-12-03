# 動的多目的・制約付きベイズ最適化

時刻によって変化する複数の目的と連続制約を、独立した時系列 GP でモデル化する。
目的は最大化に統一し、制約出力は非正の場合に実行可能とする。

```python
import torch
from robotorchan.models.temporal.multiobjective import make_dynamic_model_list
from robotorchan.acquisition.temporal_multiobjective import make_temporal_logehvi
from robotorchan.optim.dynamic import optimize_acqf_at_time

X = torch.tensor([[0., .1], [.1, .5], [.2, .9]], dtype=torch.double)
t, u = X.unbind(-1)
Y = torch.stack((1 - (u-t)**2, 1 - (u-.8)**2, u-.7), dim=-1)
model = make_dynamic_model_list(
    X, Y, decision_time=.3, train_Yvar=torch.full_like(Y, .01)
)
for member in model.models:
    member.fit()
model.eval()
reference = X.new_tensor([[.5, .1], [.5, .4], [.5, .6]])
acq = make_temporal_logehvi(
    model, reference, X.new_tensor([-1., -1.]),
    target_time=.5, objective_indices=[0, 1], constraint_indices=[2],
)
candidate, value = optimize_acqf_at_time(
    acq, X.new_tensor([[0., 0.], [1., 1.]]),
    decision_time=.3, target_time=.5, optimizer="sobol", q=2,
    raw_samples=64,
)
```

## 理論と制限

参照集合は目標時刻での事後平均によって構成する。過去の目的値を
そのまま現在の Pareto front とする方法とは異なる。参照点は目的の
悪い側に設定する。入力制約がある場合は参照集合も実行可能領域から生成する。

制約の事後平均による参照集合のフィルタリングと、候補の MC サンプルごとの
制約評価は異なる。この方法は plug-in logEHVI であり、参照 Pareto front の
不確実性を積分する noisy EHVI ではない。安全性保証もない。
異なる時刻の未到着候補を同時刻の改善に算入しない。未到着結果は
学習から除外するが、将来の情報価値を積分する非同期獲得関数ではない。

モデルの出力は独立で、同一行の全出力が同時に到着することを仮定する。
出力別の到着時刻と欠測を扱う Decoupled BO は別の契約を必要とする。
逐次シミュレーションは既存 run_temporal_al のモデル・獲得関数コールバック
を再利用できる。統合テストでは q=1/2 と遅延結果の除外を検証する。
