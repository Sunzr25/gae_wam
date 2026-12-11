# 四任务 ImageWAM 顺序入口、权限与官方 checkpoint 核对

## 2026-09-10 Qwen 缓存启动修复

首个 basketball r1 在第一个训练 batch 前因缺失任务指令缓存退出，没有产生 checkpoint。
最新入口已把单进程 Qwen 预计算限定为 `LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1`，
仅作用于该子进程；随后用训练相同的 reader 检查 train/validation 实际指令缓存，缺失即在模型初始化前退出。
八卡训练参数、数据划分和初始化不变。修复包为 `astribot_four_single_30k_20260910_r2_qwen_fix`；
原 r1 包、失败目录及日志保留。本轮没有重启训练。详细回归见 `astribot_four_imagewam_qwen_cache_fix_20260910.md`。
下方重提命令显式使用 `ASTRIBOT_RUN_TAG=r2`，不能省略后误撞旧目录。

以下为 2026-09-10 首次准备记录（提交命令已更新为 r2）。首次准备只新增顺序脚本及 CPU 检查，没有启动训练/rollout、下载权重或修改占卡队列；当时未改变 30k 训练配置和冻结源包。最新缓存修复及新包见上方更新。

## 一条平台提交命令

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh
```

申请单机 8 卡。默认 train；先检查全部四项，再依次调用原单任务入口：

1. basketball imagewam train
2. fold_towel imagewam train
3. penholder imagewam train
4. pack_gift imagewam train

每个任务仍固定 30,000 optimizer steps、global batch64（8×8×acc1），独立数据、初始化与输出目录，不混任务、不接着上一个任务的权重继续训练。每次前一子进程正常退出后才启动下一项，复用同一组 8 卡；任一项失败即停止后续项。未加入 GeoEffect 或额外 GPU 作业。

仅检查时运行：

```bash
ASTRIBOT_RUN_TAG=r2 bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_four_imagewam_sequential_30k_8gpu_20260910.sh preflight
```

脚本默认 run tag r1，保留原入口“不覆盖、不隐式 resume”的规则。中途失败后不要把整组当作自动恢复脚本重跑；已经完成的输出会被原单任务入口拒绝覆盖。需对失败项按实际完整 state 单独 resume，再用原命令运行剩余任务。

四项串行总预算 120,000 step；按先前估计每项约 16–18h，合计约 64–72h，实际还取决于数据准备/磁盘/硬件，平台时限建议预留至少约 80h。本轮没有新增 GPU 测速。

## 当前挂载环境的权限检查：PASS

使用 `runuser -u nobody`，UID **65534**，不是 root：

- 顺序入口与单任务入口均为 0755；四个 task YAML、冻结 source.tar 均为 0644；父目录可遍历。
- 顺序入口完整运行四项 CPU preflight：全部退出成功。
- 在专属新 run parent 创建临时目录，解压实际 source.tar，读取全部 **858** 个 src/configs/scripts 文件，创建 logs 并写入文件：成功。
- 本地 `/tmp` 创建/写入 task cache：成功。
- 对四任务全部 **3,735** 条轨迹逐文件打开并读取首字节：**14,940** 个 parquet/三相机视频均可读；此外检查各 root 的 info/task 元数据。
- FLUX 基础权重、AE、Qwen 三个权重分片及必要配置均可读；外部 FLUX Python 源文件可读。
- 官方 LIBERO / RoboTwin policy checkpoint 也以同 UID 读取并做 CPU 结构解析成功。

| Task | 轨迹数 | 已打开读取的数据文件 |
|---|---:|---:|
| basketball | 898 | 3,592 |
| fold_towel | 978 | 3,912 |
| penholder | 799 | 3,196 |
| pack_gift | 1,060 | 4,240 |

新 output parent 仍是 `/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1`（0777，仅该实验目录）。未对共享根目录、旧任务或原始数据做递归 chmod。测试临时目录由测试本身清理，不涉及历史 checkpoint。

CPU 测试 `tests/test_astribot_sequential_launcher.py`：**4 passed**。以独立假子脚本验证完整顺序、只预检不训练、训练失败停后续、预检失败不启动训练；没有执行真实 train 子命令。

权限复现脚本：`scripts/analysis/audit_astribot_sequence_permissions_20260910.py`。这是当前挂载/UID 的验证，不代表另一个平台容器缺少 `/intern` 挂载、不同 ACL 或配额不足时也能运行。

## 官方 ImageWAM checkpoint：已经下载两份 4B policy

不是把 FLUX/Qwen 基础模型误认为 ImageWAM policy。两份目录都含 `model.pt`、`config.yaml`、`dataset_stats.json`、模型卡和 Hugging Face 完成下载 metadata。

共同路径前缀：

`/data/user/gae_wam/ImageWAM/checkpoints/imagewam_release/`

| 模型 | 本地 model.pt | 字节数 | 保存 step | action / proprio 维度 |
|---|---|---:|---:|---|
| ImageWAM FLUX.2 4B LIBERO | `libero/flux2_klein_4b/model.pt` | 9,035,379,577 | 34,720 | 7 / 8 |
| ImageWAM FLUX.2 4B RoboTwin | `robotwin/flux2_klein_4b/model.pt` | 9,035,500,409 | 69,900 | 14 / 14 |

发布来源及固定 revision：

- [官方 LIBERO 模型库](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO)，本地下载 revision `5d1b7651b6a0e863fe0556ddc409213c38f6ee85`；保存 metadata 时间对应 2026-07-08。
- [官方 RoboTwin 模型库](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin)，本地下载 revision `ca99fe8a80bb4d7252b733996772347ba361d4f1`；保存 metadata 时间对应 2026-08-09。

本轮通过 Hugging Face API 读取这两个固定 revision 的 model.pt 文件信息，确认本地字节数与发布 size 完全相等，完成下载 metadata 中的 LFS OID 与发布记录一致。另用 CPU `FakeTensorMode` + `torch.load(weights_only=True, mmap=True)` 解析两份 checkpoint，均有 `mot`（407 entries）、`step`、`torch_dtype`、`proprio_encoder`；action encoder shape 分别是 `[1024,7]` / `[1024,14]`。没有实例化 4B GPU 模型，没有扫描全部 18GB 张量重新计算 SHA256，也没有声称做过完整数值或部署测试。

RoboTwin 下载缓存里还有一个 **0 字节**的旧 `.incomplete` 占位文件；正式 `model.pt` 已在，大小与发布记录一致且结构可解析，不能据该空占位文件判断权重尚未下载。未删除它。

## 与本次真机初始化的关系

当前四项仍采用先前确认的 **FLUX 基础模型 + 相同 seed 新建的 34D ActionDiT / proprio encoder**，`resume=null`、`action_dit_pretrained_path=null`。本轮只确认官方 checkpoint 是否存在，**没有自动切换成官方 policy 初始化**。

官方 LIBERO / RoboTwin 的 action/proprio 维度分别是 7/8 和 14/14，与本次星尘的 34/34 不同，不能未经适配就当作完整星尘 policy 加载。若以后选择从官方 policy 迁移，需要单独确定兼容参数加载及输入/输出头初始化方案，且 ImageWAM 与 GeoEffect 应保持一致。
