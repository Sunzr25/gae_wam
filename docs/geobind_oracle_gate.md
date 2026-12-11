# GeoBind frozen-base oracle gate

## Purpose and current status

This gate asks a deliberately cheaper question before another 4B run:

> Given a frozen ImageWAM prediction/context, can a small branch explain the
> expert action change caused by one matched physical role intervention?

It is not a policy evaluation and a synthetic unit test is not evidence for
the method.  As of 2026-08-09, the model, validator, metrics, synthetic
regressions, planner gate, and first real five-branch smoke are implemented.
That `beat_block_hammer` seed contributes 30 strictly reindexed aligned pairs,
but a scientific archive has not yet been exported: the remaining independent
seeds and tasks still need collection.

Implementation:

- `src/gae_wam/models/backbones/geobind_oracle.py`
- `scripts/analysis/run_geobind_oracle_gate.py`
- `tests/test_geobind_oracle.py`

## Arms

| Arm | Relation input | Question |
|---|---|---|
| A0 | absolute XYZ + validity, deterministically built from the same EEF/manipuland/goal nodes as A1 | Are relative role relations better than a fair same-information absolute control? |
| A1-meta | A1 assignments/validity, with every metric coordinate zeroed | Is the head exploiting role/phase metadata without reading metric geometry? |
| A1 | typed current EEF→manipuland and manipuland→goal edges | Are task-role relations useful without paired supervision? |
| A2 | A1 plus symmetric fixed-context paired response loss | Does true expert-replanned intervention supervision add value beyond A1? |
| A3 | A2 plus clean future relation delta | Diagnostic upper bound only; never a runtime input by default |

All arms in one fold use the same initialization and exactly the same factual
minibatch stream. Pair sampling has a separate RNG, so adding the A2 loss does
not silently alter later factual batches. Publication evidence repeats the
grid at optimization seeds 13/29/47. The base ImageWAM context and prediction
are detached. The small head
returns

\[
f(h,r)-f(h,0),
\]

so a null relation gives a bit-exact zero residual.  Gripper and phase are
appended to the base context, not to `r`; they cannot produce a correction by
themselves when geometry is absent.

For a matched pair, A2 never subtracts predictions that use two different RGB
contexts. It evaluates the crossed relation replacement in both fixed contexts:

\[
\tfrac12[(\delta(h_0,r_1)-\delta(h_0,r_0))+
(\delta(h_1,r_1)-\delta(h_1,r_0))].
\]

Thus a changed post-intervention image cannot by itself explain the relation
effect. If `r_0 == r_1`, this response is exactly zero even when `h_0 != h_1`.

## Dynamic semantic edges

The two semantic actor slots are not left/right arm slots.  Handover also
changes which arm owns an object.  The canonical inputs therefore include:

- `manipuland_eef_assignment[N,M=2,E=2]`;
- `manipuland_goal_assignment[N,M=2,G=2]`.

The feature builder materializes every selected metric edge, its distance, and
its validity.  Inactive or invalid edges are exactly zero.  A handover frame
may activate both EEF edges for one manipuland.  This avoids the incorrect
shortcut `manipuland_slot_0 == left_arm`.

## Scientific NPZ v2 contract

The runner uses `allow_pickle=False` and rejects missing/non-finite fields.  In
addition to cached base context/action, expert target action, roles, edge
assignments, and gripper/phase, scientific mode requires:

- `provenance=robotwin_expert_replanned_v1`;
- `schema_version=2` and exactly two samples per sample-level `pair_id`;
- exact `base_action/action_target[N,16,14]`, with the target declared as
  `joint_action[t+1:t+17]`, and a nonconstant frozen `base_hidden` captured
  post-MoT/pre-action-head;
- the pinned official ImageWAM checkpoint, RoboTwin action-normalization
  statistics, release configuration, Qwen context length 128, compact camera
  layout, denormalized base-action semantics, exact official release
  repository/revision, arm-neutral instruction provenance, observation-hash
  semantics, image-decode semantics, and their SHA-256 evidence;
- the canonical collector basename `pair_manifest.json` plus a sorted,
  unique relative-path/SHA-256 list whose canonical selection digest matches
  `pair_manifest_selection_sha256`;
- equal `task_id`, `episode_id`, `base_group_id`, `branch_pair_uid`,
  `event_index`, `phase_index`, `progress_bin`, scene-nuisance hash,
  task-context hash, role-schema hash and assignment provenance inside a pair;
- nonnegative event/phase indices, `phase == phase_index`, progress bins drawn
  only from `[1,5,8]`, and exact 10-bin quantization of `phase_progress`;
- lowercase 64-character SHA-256 scene/task/role fingerprints and the exact
  canonical dynamic-semantic assignment provenance;
- normalized phase-progress mismatch no larger than 0.10;
- base member `intervention_kind=base` and intervention member one of
  `m_shift`, `g_shift`, `mirror_lr`, or `sham_replan`;
- distinct `expert_plan_id` values and
  `replan_provenance=fresh_official_play_once_need_plan_true`;
- `action_path_reused=false`;
- measured, non-zero, axis/direction-consistent `role_delta_xyz_actual` for
  M/G shift; mirror is explicitly a symmetry diagnostic rather than a
  single-edge causal intervention;
- a geometry-preserving, independently replanned sham with zero declared role
  delta for every task×seed;
- at least four tasks, **20 independent shared-base seeds per task**, and all
  M/G/mirror/sham branches for every seed. Frame count never substitutes for
independent seed count.

These frozen-cache and archive-v2 checks are scientific-mode requirements.
`scientific=False`/`--allow-noncanonical-provenance` remains a development
path and continues to accept legacy action shapes, constant fixture features,
and archives without the frozen-cache evidence block; its output is not
scientific evidence.

The branch-level pair emitted by the simulator is not copied unchanged onto
every frame.  After trajectory alignment, every
`(branch_pair, event, progress_bin)` must receive a new sample-level `pair_id`.
Otherwise the archive validator correctly rejects more than two members per
pair.

## Required trajectory alignment

Base and intervened experts may produce different trajectory lengths.  The
exporter must not pair equal absolute frame indices.  It must:

1. align the same task and intervention branch by `event_index`/skill phase;
2. use normalized progress only within that event;
3. keep both members from independently replanned expert trajectories;
4. attach the expert action chunk and frozen-base prediction at the aligned
   observation;
5. keep an entire pair in one split.

Only pre-registered interior progress bins `[1,5,8]` are exported.  For an
aligned observation at raw frame `t`, the 16-step expert target is
`joint_action[t+1:t+17]`; hence `t+16<F` is required and tail padding is
forbidden.

The split and bootstrap unit is always the shared base `task×seed`, not a pair,
branch, event, frame, or action dimension. Metrics are first averaged inside a
seed and only then are seeds resampled. Scientific mode rejects episode split
and requires explicit held-out/validation task names. Publication evidence is
the preregistered 4-task × 3-optimization-seed grid; one fold is diagnostic.

## Decision semantics

The runner reports seed-normalized relative action error reduction, strict
same-event wrong-relation controls, fixed-context response cosine/R² and
clustered CIs. It reports M-shift, G-shift, mirror and sham separately, and it
separates expert/base/adapter total action deltas from the residual correction
effect. A2 checkpoint selection uses the preregistered factual+pair validation
objective.

One fold returns `GO_ORACLE_SIGNAL_ONE_FOLD` only if all of the following hold:

1. A2 itself passes every mechanism check, `pair_weight>0`, at least 20 held-out
   seeds, response cosine ≥0.50 and element R² ≥0.20;
2. A2 beats fair A0 by at least 2 percentage points of relative error reduction
   with positive paired seed-bootstrap CI;
3. A2 beats A1 by at least 1 point of relative reduction and 0.05 response
   cosine, both with positive paired seed-bootstrap CI;
4. metric geometry beats A1-meta, M/G direction checks pass, and physical
   expert response is at least twice sham-replan response.

Only all 12 preregistered folds passing produces
`GO_ORACLE_SIGNAL_ALL_FOLDS`. This still does **not** directly authorize the RGB
student: the separate oracle rollout gate (+5 pp, clean drop ≤1 pp) remains.
Malformed/non-canonical input is `BLOCKED_INVALID_INPUT` and exits two. A3 is
an upper bound, requires fixed K/dt metadata, and never authorizes a future
token by itself.

## Commands

Contract-only validation:

```bash
cd /data/user/mask3dimagewam/maskimagewam
PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/analysis/run_geobind_oracle_gate.py \
  --archive /path/to/geobind_oracle_v2.npz \
  --output artifacts/geobind/oracle/contract.json \
  --contract-only
```

One explicit diagnostic fold:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/analysis/run_geobind_oracle_gate.py \
  --archive /path/to/geobind_oracle_v2.npz \
  --output artifacts/geobind/oracle/beat_block_hammer_test.json \
  --test-task beat_block_hammer \
  --validation-task handover_block \
  --steps 1000 --device cuda:0
```

Publication grid (four held-out tasks × seeds 13/29/47):

```bash
DEVICE=cuda:0 STEPS=1000 \
  bash scripts/analysis/run_geobind_oracle_grid.sh \
  /path/to/geobind_oracle_v2.npz \
  artifacts/geobind/oracle_grid
```

The final machine-readable decision is
`artifacts/geobind/oracle_grid/grid_summary.json`.

Current regression:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python -m pytest -q \
  tests/test_geobind_oracle.py \
  tests/test_geobind_oracle_grid.py \
  tests/test_robotwin2_role_interventions.py
```
