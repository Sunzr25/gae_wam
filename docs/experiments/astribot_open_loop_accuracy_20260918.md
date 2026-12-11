# Astribot 四任务逐帧开环动作准确率

用户授权：在现有八卡占卡队列执行；不训练、不运行模拟器、不连接机器人。
固定四任务各自的 ImageWAM / GeoEffect seed42 step030000，共8个模型；一卡一个模型。

## 固定协议

- 原有每任务50条整轨迹验证集，200条、60,959帧，两方法共121,918次查询。
- stride=1，每帧输入真实当前三相机RGB、34D状态、原始指令。
- 完整10步去噪，从噪声预测16×34动作；不输入未来图像、GT动作、teacher或mask。
- 直接复用部署 `AstribotImageWAMPolicy`，导入各自run冻结的 `code/src`。
- 保留BF16、Qwen512、288×320 T-layout和各自归一化统计。
- 每帧seed为20260918加该任务内累计帧号；两方法及pilot/full一致。
- GT对应关系沿用训练：第1槽对command[t]，第16槽对command[t+15]；不是偷偷平移到t+1。
- 轨迹末端padding不计分；非法预测计为错误，不从准确率分母剔除。

## 指标（不是任务成功率）

对第1/4/8/16步及全部有效16步分别统计左臂、右臂、双臂：

- 位置准确率≤1/2/5cm；姿态SO(3)测地角≤5/10/15°；夹爪误差≤10/100。
- 联合准确率：双臂同时≤2cm、≤10°且两夹爪同时≤10/100。
- 平均误差、P95误差、预测无效数、夹爪越界数。
- 保持当前观测姿态不动的baseline，使用完全相同GT、窗口及分母。
- motion窗口由共同GT决定：有效窗口内，相对首个GT命令任一臂位移≥1cm、旋转≥5°或夹爪变化≥10；其余称low_motion，不声称物体静止。
- 逐轨迹表及pooled窗口表都保存；不对重叠窗口假设独立，不从这些百分比推闭环成功率或显著性。
- 无效预测的误差均值仅对有限误差计算，准确率仍保留其分母；coverage/invalid数量必须同时报告。
- 运动范围、碰撞、硬件状态来源和实际时延仍需现场验收，统计容差不是安全限制。

## 执行

CPU准备后，在同一已分配8卡队列先pilot，再full。
Pilot为每模型第一条验证轨迹的首帧、中间帧及末端完整窗口，共24次预测。
所有模型输出有效且frame/seed/GT配对检查通过后才扩展；不以哪种方法更高作为继续条件。
没有自动重试、覆盖或best-of选择。

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_open_loop_8gpu_20260918.sh pilot
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_open_loop_8gpu_20260918.sh full
```

输出根：`artifacts/astribot_open_loop/20260918_r2/`。
首轮r1在模型实例化前因既有部署适配器错误传入WAN专用参数
`skip_dit_load_from_pretrain`而退出，0次预测；已移除FLUX工厂不支持的参数。
r1失败日志完整保留，不覆盖。该修复不改变checkpoint、去噪步骤、归一化或模型输入。
`manifest.json`固定模型、完整数据身份及阈值。
每个phase/model输出逐轨迹NPZ（预测、GT、状态、帧号、seed、valid、误差、时延）、JSON来源、metrics.csv、per_episode_metrics.csv和progress.json。
每模型固定前三条验证轨迹画XYZ/夹爪首动作曲线，不按结果选图。
phase完成后生成comparison.csv、all_metrics.csv、validation_report.json和index.html。

单独保存pilot/full，pilot不混入full分母。已有64窗口验证及训练结果不覆盖。
旧config里的临时prepared_root不作为当前数据路径；按冻结validation manifest直接读持久化Parquet和原始三路视频。

## 实际执行记录（2026-09-18 UTC）

- 62项CPU回归通过，覆盖物理单位、SO(3)、双臂联合门槛、padding、无效预测保留分母、
  运动标签独立于预测、配对帧/seed一致、唯一hold基线、浏览页输出及八个实际冻结工厂的参数签名。
- 非root UID65534通过8个checkpoint/配置读取和新输出根写入检查；shell入口0755。
- r1 pilot队列 `20260918T084908880383Z__astribot-open-loop-pilot-20260918__9c3d`：
  在实例化前失败，没有预测；日志保留。仅修复独立部署适配器的工厂参数，没有修改冻结训练代码。
- r2 pilot队列 `20260918T085202398988Z__astribot-open-loop-pilot-r2-20260918__3b01`：
  08:52:04—08:53:04，GM302-6，8×A800-SXM4-80GB，退出码0。
- 8模型×3观测=24次预测全部有限、无无效输出，配对的帧/采样seed/GT/state/有效步掩码一致。
- 单模型加载38.2—52.7秒；首查询0.72—0.86秒，后续查询0.25—0.29秒。
  `torch.cuda.max_memory_allocated`约9.78GiB/卡，不等于驱动报告的全部占用。
- pilot图已打开抽查；仅3个抽样点，不把连线解释成实际执行轨迹。
- full通过pilot技术验收后单独入队，沿用完全相同阈值、种子、模型和输入。
  每模型50条，全部121,918次查询；不根据pilot分数调整配置。
  队列ID：`20260918T085416695746Z__astribot-open-loop-full-r2-20260918__2e8f`，
  08:54:17 UTC在GM302-6开始执行。不要重复提交同一个full目录。
