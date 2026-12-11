"""Summarize completed checks without treating an offline pass as robot approval."""
import argparse
import json
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]


def main(root):
    cpu=json.loads((root/'cpu/report.json').read_text())
    gpu=[json.loads(p.read_text()) for p in sorted((root/'gpu_final').glob('*/report.json'))]
    expected={(p,m) for p in ('basketball','fold_towel','penholder','pack_gift') for m in ('imagewam','geoeffect')}
    assert {(r['profile'],r['method']) for r in gpu}==expected
    stream=[json.loads((root/f'stream_{m}/report.json').read_text()) for m in ('imagewam','geoeffect')]
    cases=[c for r in gpu for c in r['cases']]
    summary=dict(deployment_ready=False,physical_execution_cleared=False,
        gpu_models=len(gpu),gpu_cases=len(cases),
        gpu_smoke_passed=all(r['static_model_and_wire_checks_passed'] and r['rtg_checks_passed'] for r in gpu),
        prediction_reproduction_max_abs_error=max(c['max_abs_diff_from_saved_prediction_after_same_postprocessing'] for c in cases),
        local_single_exchange_seconds=[min(c['local_end_to_end_seconds'] for c in cases),max(c['local_end_to_end_seconds'] for c in cases)],
        peak_gpu_allocated_gib=max(r['peak_gpu_allocated_gib'] for r in gpu),
        cpu_test_returncode=cpu['tests_returncode'],server_nonroot_preflights_passed=cpu['all_server_preflights_passed'],
        rtg_trajectories=cpu['trajectories'],rtg_chunks=cpu['chunks'],rtg_samples=cpu['samples'],
        rtg_raw_gripper_violations=cpu['raw_gripper_violations'],rtg_final_contract_failures=cpu['final_contract_failures'],
        rtg_head_limit_violations=cpu['head_limit_violations'],rtg_other31_unchanged=cpu['other_31_dimensions_unchanged'],
        rtg_max_torso_residual_m=cpu['max_final_torso_residual_m'],
        continuous_checks=[dict(method=r['method'],responses=len(r['responses']),
            failed_age_checks=len(r['expired_controller_ticks']),controller_samples=r['controller_samples'],
            max_age_seconds=r['max_controller_action_age_seconds'],
            uninterrupted=r['uninterrupted_under_current_05s_guard']) for r in stream],
        blockers=['Continuous inference trips the unchanged 0.5s controller age guard before the next response.',
            'Robot Python3.8/ROS Noetic/installed SDK and its RTG binary not validated on the device.',
            'Task-specific reviewed initial joint poses and measured/desired state-source provenance need onsite confirmation.',
            'No full IK, joint reachability, collision or live WBC test; torso orientation manifold not projected.'],
        hardware_commands_sent=0,training_started=False,simulation_rollouts=0,
        used_local_gpu='A800-SXM4-80GB:0; sequential',eight_gpu_hold_node_used=False,
        other_jobs_modified=False,checkpoints_modified=False)
    with (root/'validation_report.json').open('x') as f:
        json.dump(summary,f,indent=2,ensure_ascii=False,allow_nan=False)
    rows=[]
    for r in gpu:
        t=[c['local_end_to_end_seconds'] for c in r['cases']]
        rows.append(f"| {r['profile']} | {r['method']} | {len(t)} | {min(t):.3f}–{max(t):.3f} | {r['rtg_checks_passed']} |")
    stream_rows=[]
    for r in summary['continuous_checks']:
        stream_rows.append(f"| {r['method']} | {r['responses']} | {r['failed_age_checks']}/{r['controller_samples']} | {r['max_age_seconds']:.3f} | 不通过 |")
    text='''# Astribot 四任务上机前验证 · 2026-09-18

## 结论

**8 个正式模型的单次推理—通信—RTG—指令编码链路已通过，但当前配置不放行连续真机控制。**
实际连续推理暴露了 0.5 秒动作时效保护与现有速度不匹配的问题；没有放宽保护、修改采样步数或偷偷忽略失败。
GPU 测试用本机获授权的单张 A800 顺序完成，未占用八卡机，未连接机器人。

## 新发现和修复

1. 默认服务环境缺 `websockets`。仅在独立 runtime 路径复用本机已安装的 16.1 包；不安装依赖，不改已有环境。
   启动脚本和 preflight 已纳入此依赖。原失败记录保留在 `gpu/basketball_imagewam/`。
2. 原客户端异常分支引用不存在的 `websockets.exceptions.ConnectionError`，改为实际的 `OSError/WebSocketException`，并加回归。
3. 真实 RTG 插值会令已限幅夹爪再次越界。`send_absolute` 在最终出口重新应用同样的夹爪 0–100 限幅及 chassis 系躯干 y 平面约束。
   其余 31 维不变；仍严格拒绝 NaN/Inf、错误形状和退化旋转。不是取消入站检查。修复前记录保留在 `gpu/basketball_imagewam_r2/`。

没有改 checkpoint、权重、teacher、模型输入、图像处理、动作归一化、10-step 推理或两方法的比较设置。

## 正式 checkpoint GPU 测试

四任务均使用各自 `*-s30000-seed42-r2/checkpoints/weights/step_030000.pt`，并实际从各自 run/code/src 加载。
每条原始指令选择一个 validation episode 的起始、中间和末端前 16 帧；收纳笔包含两条指令，因此每种方法 6 个 case。
相机为 `cam_high` 720×1280、左右腕 360×640；网络是真实 localhost WebSocket，只有最终 SDK sender 使用记录替身。

| 任务 | 方法 | 观测测试点 | 单次端到端秒 | RTG 最终指令编码 |
|---|---|---:|---:|---|
'''+ '\n'.join(rows)+f'''

共 {summary['gpu_cases']} 个 case。与保存预测经相同后处理后的最大绝对差为 {summary['prediction_reproduction_max_abs_error']:.3g}；峰值 GPU allocated 为 {summary['peak_gpu_allocated_gib']:.2f} GiB。
这是显存分配值，不是整个进程的 nvidia-smi 显存占用。无 OOM。

## CPU / 插值 / 非 root 权限

- 完整测试输出见 [cpu/tests.txt](cpu/tests.txt)，返回码 {cpu['tests_returncode']}。
- 8 个真实服务入口由 `nobody` 用户执行只读 preflight：全部通过 = {cpu['all_server_preflights_passed']}。
- 对 {cpu['trajectories']} 个 episode×method 文件，检查 {cpu['chunks']} 个实际 RTG chunk、{cpu['samples']} 个控制采样点。
- 每条轨迹先用 8 个相邻间隔为 8/30 秒的保存预测做更新，再独立检查中点与末端；不是全量逐帧 RTG 验证，也不是闭环 rollout。
- 插值原始夹爪越界采样点 {cpu['raw_gripper_violations']}；原始范围 {cpu['raw_gripper_range']}。最终出口编码拒绝数 {cpu['final_contract_failures']}。
- 最终头部已知角度限制越界 {cpu['head_limit_violations']}；其余 31 维逐元素未改 = {cpu['other_31_dimensions_unchanged']}。
- 最终躯干位置平面最大残差 {cpu['max_final_torso_residual_m']:.3g} 米。这不证明全部躯干旋转、手臂 IK、关节速度/加速度或碰撞安全。
- Python3.11 下的真实 RTG 已检查；不能代替机器人 Python3.8 二进制的现场检查。

## 连续推理：真实失败，尚未修复

用篮球两种模型各进行 10 次连续返回。原生 RGB 按名义 30 Hz 重复发送，实际 GPU 推理，控制器时效检查按约 100 Hz 采样。
重复输入只用于通信/调度负载，不是 10 条独立任务，也不产生成功率。

| 方法 | 返回段数 | 超时采样/控制采样 | 最大动作年龄秒 | 当前 0.5s 保护 |
|---|---:|---:|---:|---|
'''+ '\n'.join(stream_rows)+'''

接收一段时的年龄约 0.3s，并不代表在等待下一段时始终小于 0.5s。
真实控制器会在首次超时处停止；测试观察器继续计数只为诊断，没有发送任何动作。
本机 localhost 测试未含真实网络、ROS 相机和共享内存调度，因此不能据此保证现场时延更小。

下一步需要单独处理连续调度协议：优先保持 0.5s 保护并降低最坏情况延迟；若现场正式协议区分入站 freshness、chunk 有效期和无更新 watchdog，需按 RTG 的 16/30Hz、speed_rate=0.25 重新核对后再决定。
**不能只把阈值加大，或把推理时间当成控制周期，就宣称解决。**

## 现场仍需确认

1. Python3.8、ROS Noetic、设备上实际 SDK/机器人型号和 RTG 库版本。
2. 四任务分别经过操作者复核的 25D 初始关节姿态；不能任意拿一帧数据自动驱动机器人。
3. 采集时 `cartesian_pose_state` 是实测还是 desired/WBC，并确认工具、chassis 坐标系、左右腕与 RGB 顺序。
   历史 `astribot_eval state_type=current` 实际混合 current/desired，不能等同于新入口的全 measured。
4. 真机网络、相机帧龄/同步、IK/WBC/碰撞、限速与急停。当前投影只解决必要的位置约束，不是完整运动学可实现性认证。

本机四个机器人 preflight 均如实失败：缺机器人 Python3.8/ROS Noetic 环境、未指定已安装 SDK、未指定已审核初始姿态。详见 cpu/report.json。

## 可复现命令

项目工作目录：`/data/user/mask3dimagewam/maskimagewam`。输出目录必须是全新的。

```bash
# 单卡，8 个 checkpoint 顺序，绝不连接机器人
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_astribot_runtime_validation_20260918.sh artifacts/astribot_deployment_validation/NEW/gpu_final

# CPU：真实 RTG、回归测试、8 个非 root preflight
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:src:artifacts/runtime/astribot-deployment-py311 /data/user/mask3dimagewam/.target3d_venv/bin/python -m scripts.deployment.validate_astribot_cpu_20260918 --output artifacts/astribot_deployment_validation/NEW/cpu

# 连续推理：分别对 imagewam / geoeffect 执行，保留失败结果
for method in imagewam geoeffect; do
  CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.:artifacts/runtime/astribot-deployment-py311 /data/user/mask3dimagewam/.target3d_venv/bin/python -m scripts.deployment.validate_astribot_stream_20260918 --method "$method" --output "artifacts/astribot_deployment_validation/NEW/stream_$method"
done

# 完成全部检查后汇总；不会将 continuous failure 写为 ready
/data/user/mask3dimagewam/.target3d_venv/bin/python -m scripts.deployment.report_astribot_validation_20260918 --root artifacts/astribot_deployment_validation/NEW
```

机器人端另备 `astribot_eval/script/imagewam_offline_dryrun.py`，在实际 Python3.8 环境中对本目录任一 GPU case NPZ 执行：

```bash
python3.8 /path/to/astribot_eval/script/imagewam_offline_dryrun.py --profile basketball --fixture /path/to/gpu_final/basketball_imagewam/root000_episode000000_frame000000.npz
```

连续测试发现时效失败会保留报告并返回2。该 dryrun 不加载 ROS 节点/SDK 实例、不连接设备；本机 Python3.11 实测编码与21次 RTG→记录替身调用通过，但由于不是3.8按设计返回2。无论退出码如何，都不构成物理动作授权。

## 文件变化与运行边界

新增：`scripts/deployment/validate_astribot_{runtime,cpu,stream}_20260918.py`、本报告汇总脚本、`scripts/flux2/run_astribot_runtime_validation_20260918.sh`、`tests/test_astribot_final_constraints_20260918.py`、机器人侧 `imagewam_offline_dryrun.py`。
修改：服务 launcher 的独立依赖路径、服务 preflight、机器人 WebSocket 连接异常处理、`imagewam_contract.send_absolute` 最终约束。
所有 bash 入口为755并通过 bash -n；没有 chmod777、修改共享环境或历史模型文件。

没有训练、模拟器 rollout、机器人连接/运动、主表覆盖、其他任务终止或抢卡；八卡占卡程序未动。
'''
    with (root/'README.md').open('x') as f: f.write(text)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    main(p.parse_args().root)
