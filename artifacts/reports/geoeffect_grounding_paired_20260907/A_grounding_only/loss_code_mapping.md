# 当前代码位置（不是历史源码证明）

- `src/gae_wam/models/backbones/geometric_effect_alignment.py:714`：模块及构造函数，agreement_weight只存标量，不控制模块创建。
- 同文件 `:952`：teacher值有限性检查与 detach；confidence/validity/noise gating。
- `:993`：双向 stop-gradient Huber agreement，0.5平均。
- `:1069`：独立 shuffled-action ranking，母实验 coefficient=0。
- `:1122`：四项线性加权装配，没有按开启项数重平均。
- `src/gae_wam/models/backbones/distributed_reduction.py:40`：全局有效权重归一化及全空权重可微零。
- `src/gae_wam/models/backbones/imagewam.py:8211`：predicted clean endpoint/action effect路径；`:8243` 外层schedule，`:8758` 外层乘数。
- `src/gae_wam/runtime.py:1124`：当前实现模型创建前seed；不能替代母实验历史源证明。

候选差异仅 agreement_weight 0.5→0。严格 parent-child resolved diff 暂不签发：母实验历史 forward 代码身份未锁定。
