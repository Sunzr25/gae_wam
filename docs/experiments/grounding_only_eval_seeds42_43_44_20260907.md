# Grounding-only：evaluation seeds 42 / 43 / 44 评测准备

## 2026-09-08 就绪更新

正式训练已完成，最终 `step_034720.pt`、stats、config、Training complete 记录均已核对。
三 seed 六项 CPU preflight 通过，checkpoint_blockers 为空；非 root `nobody` 复查也通过。
本轮现有测试文件为 15 passed，未运行 GPU smoke、未启动新 rollout 或提交评测作业。
详见 `artifacts/reports/grounding_only_eval_ready_20260908T1604Z/README.md`。
下文“run/最终权重尚不存在”等内容是 9 月 7 日初次准备时的历史状态，不再是当前阻塞。

本轮只准备代码、冻结评测源码、CPU测试及权限预检。没有启动训练、模拟器评测或新GPU作业。
这里的三个seed是 **evaluation seed**；三者复用同一个training seed42的Grounding-only最终checkpoint。

## 固定范围与预算

| 评测seed | Standard LIBERO | LIBERO-Plus | 合计 |
|---|---:|---:|---:|
| 42 | 40 tasks ×25 trials =1000 | 10030 configs ×1 trial =10030 | 11030 |
| 43 | 1000 | 10030 | 11030 |
| 44 | 1000 | 10030 | 11030 |
| 总计 | 3000 | 30090 | **33090** |

Standard固定trial IDs 0..24；Plus固定trial0、完整七扰动轴；不重新筛选任务。
全量命令顺序：seed42 Standard→Plus，seed43 Standard→Plus，seed44 Standard→Plus。
每项8卡并行，一卡一个worker；三seed串行只需一组8卡。也可以每个seed单独提交，各申请8卡。
本轮不占用正在运行真机训练或其他LIBERO评测的卡。

固定checkpoint：
`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1/checkpoints/weights/step_034720.pt`

截至准备时，这个正式run目录尚不存在。**代码可以预检，正式评测尚不能启动。**
正式入口必须确认：最终权重、stats、resolved训练config可读，且训练日志有原入口写出的
`Training complete: .../step_034720.pt`。不使用中间checkpoint，不根据部分成功率改seed或选checkpoint。
同时校验training seed42、Qwen512、10epochs/global batch80、mask-disabled、双侧2D+3D grounding保留、agreement=0，
模型配置与已准备的Grounding-only standalone完全一致，实际使用min/max归一化与母实验相同。
本轮没有改变此前Grounding-only训练准备及其历史provenance限制。

## 推理协议

- 逐项对照已完成2D+3D评测的存档manager/model配置，经Hydra实际解析后要求模型和有效推理字段一致。
- Qwen context512、原始action-only ImageWAM部署图，不加载训练期GeoEffect teacher/head，无mask输入/预测。
- action horizon16、每12步重规划、10 denoising steps、等待30步、gripper二值化、无action ensemble。
- 沿用现有评测器termination/timeout逻辑，不改simulator/eval核心；Standard和Plus通过独立子进程、显式包路径切换。
- 不运行环境安装器、共享源码patch或队列控制；使用已准备的LIBERO/LIBERO-Plus环境和资源路径。
- 每个case保存自己的源码副本、checkpoint sampled fingerprint、运行时torch/MuJoCo/robosuite/Hydra版本和解析配置。
  模型权重、FLUX2依赖、benchmark包及assets仍用明确共享只读路径；不是完整系统镜像快照。

## 命令

以下均在项目目录执行，run命令应放进未来新申请的8卡评测作业，**不是平台提交器**：

```bash
cd /data/user/mask3dimagewam/maskimagewam
```

现在可执行的CPU代码预检（默认也是plan，不碰GPU/模拟器）：

```bash
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh plan all both
```

提交前就绪检查（当前应因最终权重和完成记录不存在而明确阻塞）：

```bash
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh preflight all both
```

未来权重就绪且批准后，一条作业串行完成全部六项：

```bash
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh run all both
```

或者按seed分别提交，每条都包含Standard和Plus：

```bash
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh run 42 both
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh run 43 both
bash scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh run 44 both
```

只跑一种benchmark时，最后一个参数可用`standard`或`plus`。
不要将`all`与单seed命令同时提交，防止重叠；case有执行锁并拒绝并发恢复。
参考现有Plus约21–28小时/seed，三seed加Standard建议预留约72–96小时，并按平台要求留足时限。
这是资源预算，不是已完成的GPU吞吐测试。

## 输出与权限隔离

默认输出根：
`/data/user/mask3dimagewam/maskimagewam/evaluate_results/grounding_only_eval_seeds42_43_44_v1`

每项在`seed42|seed43|seed44/standard|plus/`下保存：

- `code/`：从独立冻结包解出的评测源码；Hydra日志也只写本case私有工作目录。
- `logs/launcher.log`：评测调度进度。
- `launch_manifest.json`：固定case配置、checkpoint身份和软件版本。
- `results/<grounding-run-id>/<eval-id>/`：原始rollout、逐任务日志、summary、失败记录。
- `completion_audit.json`：任务/trial覆盖、seed、checkpoint、初态身份检查及总体成功数。

默认新建的输出容器目录使用1777（sticky bit），方便非root任务创建自己拥有的子目录；
只对这一个新目录设置权限，不递归chmod仓库或历史结果。case目录由执行用户创建，umask022。
若使用自己的可写路径，可追加`--output-root /明确的新路径`，同一case恢复必须继续使用同一路径。

非root检查发现部分旧主方法结果不可读，故将5组已有主方法的必要元数据与原始配对记录导出到
`artifacts/launch_bundles/grounding_only_eval_seeds42_43_44_20260907_r1/references/`。
保留原_result_path、初态指纹、指令、成功/失败trial及checkpoint记录，不改历史原文件及其权限，不按成功选择记录。
参考缓存用于实际配置对照与后续配对检查，不是另造rollout。

每case用`mkdtemp`建立节点本地Numba/Matplotlib/XDG缓存和私有tmux socket目录；
不复用其他任务的SESSION_NAME，不调用kill-server，不使用root-owned源码目录写Hydra日志。
若新节点已有不可写`/tmp/robosuite.log`，入口明确阻塞，需要处理该作业环境；不会自动chmod共享文件。

## 重复提交与恢复

- 完成case会先重新核验结果后复用，不重跑已有rollout。
- 未完成case默认拒绝隐式恢复；确认旧作业已退出后，显式追加`--resume`。
- 恢复必须同一配置、checkpoint fingerprint、输出目录、运行账号；只接续本case缺失的canonical tasks。
- 沿用原result registry按完成时间/路径决定canonical结果及归档非canonical记录的规则，不按成功优先。
- 不完整/错误记录不当作完整结果，任何case出错即停止后续case。不会切换checkpoint或自动重训。
- 这个`--resume`只恢复评测，绝不恢复或改动训练。

## 与2D+3D的对比与当前缺口

最终比较方向固定为 **2D+3D − Grounding-only**。已有主方法结果只读，不重跑。
每项完成后核对raw rollout的任务、trial、seed、指令、初态fingerprint、action协议，并输出真实配对四格表/净差。
不调用旧Plus“10030实例当task”的bootstrap。后续完整统计应沿用40原始task聚类、suite分层的CPU分析，
合并eval seeds仍维持40个cluster，不把task×seed当独立任务。

当前 **Standard seed44 的2D+3D没有完成结果**：Grounding-only评测可正常准备和执行，
其推理协议借用已完成Standard seed43再固定evaluation seed44；不借用seed43的结果来配对。
该项comparison标为DEFERRED，不自动补跑2D+3D。其余5项主方法结果已存在。
历史模拟器二进制/evaluator快照仍不完全可追溯，未来配对结论需保留此限制。

## 验证与停止条件

CPU覆盖六项Hydra配置解析及母方法对照、总rollout预算、公共checkpoint、seed筛选、重复plan稳定性、
推理命令fingerprint替换、缺失/中间权重拒绝、训练完成标记、agreement/teacher/Qwen/normalization漂移拒绝、
独立缓存/benchmark切换及结果manifest检查。未运行GPU smoke或任何新模拟器step。
18项CPU测试通过；非root账号`nobody`的六套配置plan通过，默认新输出容器的可写性检查通过。
这些检查不代表已验证未来checkpoint可读性或GPU节点上的完整运行环境；正式入口仍须通过就绪检查。
本轮到代码、权限预检、测试、冻结包和命令准备完成即停止，等待用户批准。
