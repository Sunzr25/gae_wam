# HPO r2: reset-local clutter bounds and technical-missing accounting

## Evidence and scope

All three r1 queues stopped on `random/dump_bin_bigbin`, seed 7100002,
before policy execution, with `UnStableError` for three garbage spheres.
The expert manifest admitted that seed, but `setup_replay_checks=0`.

An additional concrete source bug was found in frozen `_base_task.py`:
`get_cluttered_table` adds `table_xy_bias` in place to mutable default x/y lists.
With x bias 0.3, successive calls move x bounds from [-0.29, 0.89] to
[0.01, 1.19], then [0.31, 1.49], independent of reseeding. Expert rejection
counts and policy reset counts therefore affect the same seed's clutter.
Only `dump_bin_bigbin` and `put_bottles_dustbin` use a nonzero table XY bias;
only random enables clutter. A CPU test runs the actual function's coordinate
initialization and reproduces the drift; the correction copies the lists per call.

This proves reset-history leakage, not that every instability is caused by it.
No GPU/physics smoke test has been performed for r2. Stability thresholds,
physics solver, policy, checkpoint, seeds, instructions and action loop are unchanged.

## New result version, never overwrite history

Each real r1 queue has 24 complete task/phase jobs (240 valid episodes), plus
one valid dump-bin episode and one failed setup. R2:

- Reuses 23 unaffected complete jobs: 230 episodes.
- Keeps the old two affected random-task outputs as legacy, without mutation.
- Schedules both affected tasks' complete ten-seed panels once under the corrected
  reset semantics, independent of prior success/failure: 20 episodes.
- Also schedules the 75 never-started jobs: 750 episodes.
- Total new attempts per model: 770; no automatic retry or seed replacement.

This supersedes the initial proposal to retain all 241 valid episodes: once a
scene-generation bug was found, mixing affected old and corrected results was
not appropriate. The seed list is unchanged; this is a corrected HPO evaluation,
not a claim to reproduce the old physical initial states or an official main table.

New `UnStableError` during setup is recorded with `success=null`, not false;
cleanup must succeed, then the next frozen episode runs. Other exceptions remain
fatal. With missing episodes, no numeric `_result_<phase>.txt` is emitted for that
task; the queue reads validated `fixed_panel_summary.json` instead. Phase summaries
show planned/valid/missing counts and a null full-panel rate if any data is missing.
For comparisons use the intersection of valid episode identities across methods,
never compare rates computed on different valid subsets.

R2 packets are one-shot. A second submission refuses to replay claimed episodes.
Legacy launchers and shared simulator code are unchanged. Patches apply only inside
the newly prepared packet. GPU execution requires the user's platform allocation.

## Submission

Each command is one separate allocated eight-GPU evaluation job:

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e0_remaining_r2_8gpu_20260918.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_e1_remaining_r2_8gpu_20260918.sh
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_eval_robotwin_h_i1_remaining_r2_8gpu_20260918.sh
```

Append `preflight` for CPU-only checks. Do not resubmit the old r1 launchers.
Packets: `runs/robotwin-h-dev-eval-20260917/{e0,e1,i1}-remaining-20260918-r2/`.
Each has a manifest, config diff, clutter patch, evaluator patch and remaining plan.

## Independent E1 full training

```bash
bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/submit_robotwin_h_e1_full30k_8gpu_20260918.sh
```

Eight >=80GB-class H GPUs; clean-only 2500 demos (2475 train / 25 val), seed42,
global batch384, action LR1e-4, visual LR3e-5, geometry0.01, agreement0.5,
warmup1500/cosine horizon30000, full30000 steps. Fresh base initialization,
final `step_030000.pt` only, no automatic evaluation. The 6k run has no optimizer
state, so loading its weights would NOT be an equivalent resume and is not used.
Expected 32–35 hours on comparable H hardware, extrapolated from the measured E1
6k run; not a timing guarantee. Non-root CPU preflight is available with `preflight`.

## Verification performed

- 94 CPU tests passed across fixed-panel recovery, the original recovery,
  HPO preparation, runtime selection and cuRobo preflight tests (GPU subprocesses
  mocked where applicable); actual pinned evaluator loop exercised with CPU fixtures.
- Mutable-default drift reproduced; repeated corrected calls and caller-owned
  bounds remain unchanged. Valid/failed outcomes, all-invalid panels, duplicate keys,
  unknown fatal exceptions, cleanup failures and unchanged legacy results tested.
- All three real r2 packets prepared and validated: 230 retained / 770 new attempts each.
- Actual UID/GID65534 CPU preflight and output-directory creation checks passed for
  all three packets. Launchers mode755. E1 full30k non-root CPU preflight passed.
- No training, GPU smoke, model inference or simulator episode was launched.
- These tests establish code/ledger correctness, not physical scene stability on H GPUs.
