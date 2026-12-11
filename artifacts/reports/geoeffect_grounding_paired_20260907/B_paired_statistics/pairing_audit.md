# Rollout pairing audit

## PASS：日志身份和记录层配对

- 从各方法原始 `suite/gpu*_task*_results.json` 读取success_episodes/failure_episodes，不从边际成功率推四格表。
- canonical key=(benchmark,suite,original_task_id,perturbation_config_id,evaluation_seed,trial_id)，不含method；额外逐项要求 initial_state_fingerprint、instruction、axis、config_name 完全一致。
- 每臂无重复、无丢失；trial IDs严格0..24（Standard）或0（Plus）。所有给定成功数及七轴分母完全回归。
- Plus官方分类name与Standard原始task name作唯一完整前缀匹配，10030/10030唯一映射到40原始任务。两个eval seed在同一(suite,original_task_id) cluster中，没有把task×seed变成80簇。
- 每组model_overrides完全相等；存档manager的动作模式、horizon、replan、inference steps、等待步数、随机设备、mask关闭及runtime配置相等。被实际使用的min/max归一化值逐元素相同；未使用mean/std仅有浮点累加差异。
- 每方法所有raw results checkpoint_fingerprint一致，跨两个benchmark和eval seed也相同；这是日志已有sha256-sampled-v1，不宣称完整文件SHA256。
- 使用既有最终canonical result。现有result_registry.py按(完成文件mtime_ns,路径)取最早有效结果，非成功优先；本轮不执行归档、去重迁移或恢复评测，遇到活动目录重复则报错。

## 未满足严格历史协议证明：不能无条件称“严格paired analysis”

原始结果未保存每次rollout的模拟器二进制版本、完整环境配置fingerprint和当时eval源码快照；当前代码和协议manifest不能追溯证明历史环境完全相同。
当前代码timeout预算为三套400、libero_10为700，加30等待步；success/failure episode列表完整分割。未能由存档逐条核实历史termination/exception规则源码，也不能排除未记录的早期失败尝试。
因此主要结论只能称 descriptive/log-matched contrasts；本目录四格表是实际日志配对，CI/p是以共同历史协议成立为前提的条件性、探索性统计，严格协议验收仍HOLD。不能把该限制藏成“配对已全部通过”。

## Bootstrap 与多重性

旧 Plus `_bootstrap_task_delta` 用10030扰动实例当task（旧结果保留，legacy/sensitivity，不沿用）。本轮suite分层、原始40任务有放回抽样，micro/pooled成功率差，20000次，bootstrap_seed=20260907；每项percentile95% CI，不是simultaneous CI。
exact two-sided McNemar=Binomial(n10+n01,0.5)，无discordance时p=1；不处理task内相关性。
Plus合并overall两检验Holm一族；合并七轴14检验Holm另一族。分seed和Standard报告raw p。七轴已经看过，全部post-hoc/exploratory，不是预注册。
