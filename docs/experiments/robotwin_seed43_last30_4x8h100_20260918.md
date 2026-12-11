# RoboTwin seed43: last 30 tasks, four separate 8×H100 jobs

Status: **authorized for submission; not launched by the agent** (2026-09-18 UTC).

The original ImageWAM and EffectWAM managers have not been stopped, paused,
modified, or deprived of their pending tasks. They can still dispatch these
tasks. Initially the launchers refused because handoff had not occurred. The
user has now explicitly authorized duplicate computation while keeping old
jobs untouched, and will manually stop the old jobs after the original first
20 tasks finish. `dispatch_released` remains false (no fictitious handoff);
`duplicate_computation_authorized=true` independently permits the new shards.

The result-source rule is fixed before any new shard result: original packets
for the first20, new shards only for the last30. Old overlapping results are
preserved but excluded, never selected according to which run scores better.
Before stopping either old job, verify **each task in the original first20**
has 100 completed episodes; a generic count of any 20 completed tasks is not
sufficient because workers finish out of order. No stop command is executed
automatically.

## Scope

The last 30 tasks mean indices 20–49 of the original seed43 50-task manifest,
not the last 30 alphabetically and not a success-based selection. Divide them
into two disjoint 15-task groups; both methods use the same groups. Each of
four jobs uses 8 GPUs, one task worker per GPU, 100 episodes per task, **random
only**. Each job contributes 1,500 episodes; the four jobs contribute 6,000.
Already completed clean evaluation is not rerun.

Training seed 42, evaluation seed 43, the respective final step030000
checkpoints, unseen instructions, original normalization, action horizon 16,
replan 16, 10 denoising steps, compact_288x256 camera layout, model precision,
and the original expert-admission protocol are retained. The effective config
change within each prepared full50 packet is only `EVALUATION.task_name`;
the output is private to the new packet. Diffs are saved in each packet.

## Submission entries

These are the four platform entries, now authorized via the explicit duplicate
computation decision. The agent has not submitted them:

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_seed43_last30_a_8h100_20260918.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_imagewam_seed43_last30_b_8h100_20260918.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_effectwam_seed43_last30_a_8h100_20260918.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_effectwam_seed43_last30_b_8h100_20260918.sh
```

Append `preflight` to any command for a CPU-only check now. It reports
`cpu_ready=true`, `handoff_ready=false`,
`duplicate_computation_authorized=true`, `submission_ready=true`.

New packet root:

`/data/user/mask3dimagewam/runs/robotwin-seed43-last30-4x8h100-20260918-r1`

Subdirectories are `{imagewam_a,imagewam_b,effectwam_a,effectwam_b}/evaluation`.
`plan.json` records exact task lists, original packet identities and timing
sources. `handoff.json` records the user's duplicate-computation authorization
and fixed result-source rule, without claiming the old dispatch was released. A successful
future run writes `summary_random_shard`; its denominator is 1,500, explicitly
not a full50 result. No historical summaries are overwritten.

## Fixed task groups

Group A:

```text
put_bottles_dustbin
put_object_cabinet
place_cans_plasticbox
place_object_basket
stack_blocks_two
place_dual_shoes
place_burger_fries
scan_object
rotate_qrcode
move_pillbottle_pad
place_a2b_right
place_object_scale
press_stapler
place_object_stand
shake_bottle
```

Group B:

```text
stack_bowls_three
stack_blocks_three
place_can_basket
stack_bowls_two
place_bread_basket
place_bread_skillet
place_shoe
place_empty_cup
place_fan
place_phone_stand
place_mouse_pad
turn_switch
stamp_seal
place_container_plate
shake_bottle_horizontally
```

Partitioning is deterministic, balanced by actual historical seed42 task
wall times, with 15 tasks per group. It does not use success/failure outcomes.
Historical eight-slot scheduling estimates are 19.69 / 19.79 hours for
ImageWAM A/B and 20.20 / 20.52 hours for EffectWAM A/B. These are **not measured
H100 speed or a completion guarantee**. No new GPU timing test was run.

## Runtime and protocol limitations

- The prepared packets use the existing H-compatible private cuRobo build,
  with unchanged numerical compiler flags. Startup checks use the repaired
  driver-matched Vulkan setup and all-GPU cuRobo rotation check. Actual H100
  allocation compatibility is not certified by the CPU checks.
- The original expert-filtered scene admission is preserved, not replaced
  by the newer HPO fixed-manifest protocol. These runs are not guaranteed
  strictly paired across methods.
- The original frozen simulator is retained, including the known clutter
  reset limitation affecting some tasks. The HPO r2 environment patch is
  deliberately not mixed into this unfinished historical seed43 evaluation.
  A separate protocol decision would be needed to fix and rerun affected
  historical panels.
- Old managers have no implemented task-exclusion/drain interface. No handoff
  was performed: duplicate computation is explicitly authorized instead.
  Old managers and their pending queues remain unchanged.
- An exclusive per-packet execution claim prevents implicit reruns. Failed
  executions are not automatically retried.

## Validation performed

- 35 CPU tests passed across the new sharding tests and existing seed43,
  H-runtime and cuRobo setup tests.
- Bash syntax checks passed for all four wrappers and the common launcher.
- All five shell entry files are mode 755.
- All four real prepared packets passed preflight under UID/GID 65534.
- That non-root UID could read the packet manifests/configs/manager code
  and create temporary directories in the new packet/result output roots.
- Before authorization, a non-root default evaluation invocation correctly
  refused before runtime setup or GPU work. After authorization, all four
  CPU-only `check-launch` calls pass without initializing GPU runtime. Tests
  retain refusal for absent authorization, changed task identity or result
  source policy, and already-claimed shard execution.
- All four effective config diffs contain only the task-list change.

CPU test command (from the project root):

```bash
PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q \
  tests/test_robotwin_seed43_last30_20260918.py \
  tests/test_robotwin_seed43_eval_20260916.py \
  tests/test_robotwin_h_dev_curobo_20260917.py \
  tests/test_robotwin_h_dev_runtime_20260917.py
```

No training, simulator rollout, model inference, GPU probe, submission,
process termination, or historical result modification was performed.
