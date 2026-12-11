# RoboTwin 2.0 GeoBind matched-intervention protocol

The canonical version tuple is deliberately explicit:

- pair collector: `robotwin2_geobind_matched_intervention_v2`;
- role sidecar: `robotwin2_role_sidecar_v2`;
- external candidate preregistration:
  `robotwin2_geobind_candidate_preregistration_v2`;
- denominator ledger:
  `robotwin2_geobind_matched_intervention_collection_v3`.

These versions describe different artifacts. In particular, collection v3
does not imply a pair-manifest v3.

## Evidence status

`robotwin2_geobind_matched_intervention_v2` remains the canonical pair format.
Its scientific denominator is now defined by preregistration v2 and persisted
as collection v3. Previously collected pair-v1 groups remain useful
development artifacts, but they did not give base/sham and physical branches
the same explicit settle transition and therefore are not silently resumed as
v2 evidence.

The historical `robotwin_role_pairs_v2_beat_smoke_r8_20260809` run and the
first `robotwin_role_pairs_v2_primary_pilot3_20260809` attempt were created
under candidate preregistration v1. They are development/camera diagnostics
only. Even if their pair-level files remain internally valid, they do not bind
the canonical runtime task configurations below and must not be resumed,
merged, or counted by preregistration v2 / collection v3. The next canonical
collection starts from r9 (or later) in a fresh output directory.

The primary benchmark tasks are:

- `beat_block_hammer`;
- `handover_block`;
- `place_cans_plasticbox` (requires `062_plasticbox` and `071_can`);
- `put_object_cabinet`.

`scan_object` remains registered as a hard/oracle-only task.  Its low official
expert success denominator must not determine primary archive completeness.

## Commands

Preflight the default four primary tasks:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/data/run_robotwin2_geobind_pair_pilot.sh
```

Run a one-task v2 smoke (comma-separated `TASKS` is validated without `eval`):

```bash
PAIR_ACTION=collect \
TASKS=beat_block_hammer \
SEEDS=0:20 \
TARGET_SUCCESSFUL_SEEDS_PER_TASK=1 \
OUTPUT_DIR=artifacts/geobind/robotwin_role_pairs_v2_smoke \
bash scripts/data/run_robotwin2_geobind_pair_pilot.sh
```

The scientific candidate pool is repository-pinned to the ordered integer
schedule `0:100` and targets at least 20 successful core groups per primary
task. The immutable contract lives in
`configs/eval/geobind_robotwin_candidate_preregistration_v2.json`; its raw
SHA-256 is
`f27983ca38c14b36a7593139a3d49e5c5271e09b4f8464f90352b1ebb89e5272`.
Its raw hash, task order, task config, per-task merged runtime-config hashes,
typed candidate-failure policy, 4 cm intervention magnitude and seed-pool hash
are bound into pair attempts, terminal failure receipts and the collection-v3
ledger:

| task | merged runtime config SHA-256 |
|---|---|
| `beat_block_hammer` | `511f4b70ee50751ad83eb104bc6a3c923fc8ee940b5076c1366d4a531117a111` |
| `handover_block` | `9f35fbe38005c9378c347664fcbea922f6a92a04d211116d0d4f69d44ce29798` |
| `place_cans_plasticbox` | `aaa50e178fb327a20d613d4875aa49d309877f33269db71a05f72e3108c5f68c` |
| `put_object_cabinet` | `dc0e15649011c28dff7e7e95f3abc6a58c1b9590bec81cca7087654b7ee4c98d` |

The hashes are over the effective per-task configuration after RoboTwin's
configuration merge, not merely the shared filename
`demo_clean_role_pair_pilot`. A file with the same name but different merged
content is therefore a different candidate experiment.

The preregistered failure policy is type-aware: a planner/task failure writes
a terminal receipt and advances to the next candidate; an infrastructure
failure aborts the run so the same candidate can be retried; a protocol failure
aborts the collection and requires protocol resolution. These outcomes must
not be collapsed into one generic retry-or-skip rule.

```bash
PAIR_ACTION=collect \
SEEDS=0:100 \
TARGET_SUCCESSFUL_SEEDS_PER_TASK=20 \
INCLUDE_MIRROR_STRESS=1 \
bash scripts/data/run_robotwin2_geobind_pair_pilot.sh
```

`INCLUDE_MIRROR_STRESS=0` pre-registers a four-branch base/sham/M/G schedule.
`DEVELOPMENT_RETRY_TERMINAL_FAILURES=1` is an explicit development-only escape
hatch; it is never the default and is recorded in subsequent receipts.

## S0 branch protocol

For each task×seed the branch order is fixed before simulator construction by
`task_seed_balanced_cyclic_latin_v1`.  Across each consecutive block of N seeds,
every requested branch occupies every order position once.  Both the planned
and actual attempt/completion order are written to branch and pair manifests.
The order cannot depend on planner success.

Every requested branch uses a fresh task, `need_plan=true`, empty path buffers,
and one official `play_once` call.  After setup it executes exactly this common
pre-rollout sequence:

1. capture the pre-operation role and enumerated nuisance snapshots;
2. optionally apply the declared M/G/mirror intervention;
3. call `check_stable()` exactly once, including base and sham;
4. capture the post-settle role and enumerated nuisance snapshots;
5. attach the sidecar recorder and invoke the expert.

Before either nuisance snapshot is recorded, the two wrist render cameras are
explicitly synchronized from the current left/right camera-mount poses and the
scene render state is refreshed.  RoboTwin otherwise performs this update only
inside `get_obs()`, so a pre-observation snapshot would contain identity-like
wrist extrinsics that disagree with persisted HDF5 frame 0.  This synchronization
does not take a picture, step physics, or consume randomized-light RNG.

This removes the previous confound in which only physical branches received a
settling transition.  `role_delta_xyz_actual` is measured after the common
settle, not immediately after `set_pose`.

## Enumerated nuisance snapshot contract

Each v2 branch binds JSON-safe pre-operation and post-settle snapshots with
`stable_fingerprint` hashes.  A snapshot contains:

- full left/right articulation qpos and active-joint names;
- each camera name, `intrinsic_cv[3,3]`, native RoboTwin
  `extrinsic_cv[3,4]`, and `cam2world_gl[4,4]`;
- every enumerable scene actor's positive scene ID, name, position,
  quaternion, and bound task attributes;
- articulation qpos, qlimits, link IDs and names;
- declared virtual task poses;
- task class, task-config hash, actor/model bindings, and task model metadata.

RoboTwin's dual arms can be two views of one SAPIEN articulation, so v2 does
not infer completeness from `len(articulations) >= 2`.  Left/right qpos and
active-joint names are validated independently.  The snapshot also records the
`scene.get_all_articulations()` count, every robot/task/scene alias binding,
and stable SAPIEN scene identities; the validator proves that all enumerated
bindings are covered even when both robot aliases resolve to one articulation.

SAPIEN legitimately uses `-inf`/`+inf` for an unbounded lower/upper joint
limit.  v2 encodes those endpoints as JSON `null` with explicit finite and
unbounded masks.  NaN, `+inf` as a lower bound, `-inf` as an upper bound, and
`lower > upper` remain protocol failures and report the exact field path.

The top-level and sample/member `scene_nuisance_hash` binds the shared enumerated
pre-operation nuisance snapshot.  The older role-only layout digest remains in
`non_intervention_scene_fingerprint` and is not mislabeled as a complete
simulator-state capture.

This contract covers the fields listed above; it does **not** claim to bind all
simulator state.  In particular, unenumerated velocities, masses/materials,
renderer state, lighting state and RNG internals are outside this snapshot.
Papers and reports must call it an `enumerated nuisance snapshot`; terminology
that implies a complete-world or complete-simulator-state capture is forbidden.

Pair assembly recomputes `nuisance_diff_audit`.  Pre-operation snapshots must
match exactly across branches.  Post-settle robot qpos, camera calibration,
articulation qpos/limits, and model identity must also match exactly.  Actor or
virtual-pose changes are allowed only for attributes explicitly named by the
physical intervention locator.  Sham has an empty allow-list.  A stale or
hand-edited diff receipt is rejected by `validate_pair_manifest`.

## Core completeness and optional mirror stress

The scientifically core changed branches are `sham_replan`, `m_shift`, and
`g_shift`.  `mirror_lr` is an optional stress branch:

- a core branch failure rejects the whole seed and writes a terminal seed
  failure receipt;
- a mirror failure removes only mirror's private partial files, writes
  `_branch_failures/mirror_lr.failure.json`, and may finalize the core group;
- `pair_level_completeness.format` is
  `robotwin2_geobind_pair_level_partial_success_v2`;
- `core_complete`, successful kinds, mirror requested/completed state, and all
  branch failures are explicit;
- mirror success or failure never changes the primary denominator.

This is pair-level partial success, not silent missing data.  Exporters should
consume sham/M/G as core and treat mirror as stress.

## Initial-state response estimand

Canonical M and G interventions request exactly **4 cm** translation of the
registered actor or virtual role on the pre-registered task axis.  The measured
post-settle delta and its axial/off-axis tolerance audit remain authoritative.
Any other requested magnitude is a separately versioned development protocol
and is not scientific-v2 evidence.

Each base-vs-sham/M/G pair (and mirror when successful) has exactly one
deterministic frame-0 aligned sample:

- `estimand=initial_state_layout_response`;
- both members have `frame_index=0`;
- action target is native `joint_action[1:17]` (`action_horizon=16`,
  `expert_action_offset=1`, no padding);
- `anchor_stage=rollout_frame0_post_common_settle_pre_action`;
- `primary_eligible=true` only for primary tasks and sham/M/G when neither
  member's 16-step target crosses an official move event.

The frame-0 decision rule is intentionally asymmetric.  The official expert
plans primitives lazily, so the first 16 actions usually cover the initial
grasp.  A positive sham-subtracted **M-shift** response is the frame-0 hard
signal gate.  **G-shift** at frame 0 is only a planning-locality diagnostic and
has no required sign.  G's final value must be measured with a closed-loop
policy G-token ablation rollout.  Later G-aligned rows are total trajectory
effects of the initial intervention, never local action Jacobians.

Later same-event/progress-bin samples use
`estimand=trajectory_total_effect_auxiliary`,
`primary_eligible=false`, and the fixed interior bins `[1,5,8]`.  They are
diagnostics, not substitutes for the initial-state estimand.

Sidecar v2 records the exact event index of all 16 target actions,
`action_chunk_crosses_event`, and transition count.  The transition count
includes the observation-event to first-target transition.  Incomplete tail
anchors contain no fabricated targets and cannot be exported.

## Role sidecar v2

The path and format are jointly frozen as `role_sidecar_v2/` and
`robotwin2_role_sidecar_v2`, with
`assignment_provenance=role_sidecar_v2_explicit_dynamic_semantic_assignment`.
The role-schema and exact move-event-schema hashes are copied into the pair
manifest.  `raw_move_index` is never clamped, event coverage must be complete
and monotonic, and unknown/extra moves fail closed.

Two padded manipuland and goal slots retain explicit validity, dynamic
manipuland→EEF and manipuland→goal assignments, EEF/gripper state, exact move
event, phase, within-event progress, and the 16-action event context.  In
particular handover uses all seven official move events and changes semantic
assignment from giver, to both EEFs, to receiver.

`phase_progress` and `progress_bin` are computed only after the complete
rollout length is known.  They are post-hoc auxiliary alignment metadata,
never a real-time model input or a primary causal covariate.

Two task-specific caveats are mandatory in downstream analysis:

- `put_object_cabinet` G moves the cabinet root, including its articulated
  drawer/part and receptacle geometry.  It is a coupled receptacle-assembly
  intervention, not a single-edge G intervention.
- `beat_block_hammer` G moves along x and may cross the workspace midline,
  changing active-arm assignment.  Those seeds must be reported in an
  `assignment-switch` subgroup.

## Failure and denominator accounting

Scientific seed receipts use `robotwin2_geobind_seed_failure_v3` and bind a
type-aware disposition. `planner_task_failure` is a terminal candidate outcome
and advances the denominator. `infrastructure_failure` is a retryable attempt
receipt (`resume_terminal=false`): collection aborts, then retries the same
candidate after recovery. `protocol_failure` blocks the collection until the
protocol defect is resolved. A corrupt, unknown, or disposition-inconsistent
receipt fails closed. Receipt v1/v2 files remain ignored historical development
artifacts and never become scientific candidate outcomes.

`collection_manifest.json` v3 contains every task×candidate-seed row,
including not-considered rows after the target has already been reached. It
records the complete candidate denominator, attempted/considered counts,
reused groups, terminal skips, seed failures, optional branch failures,
task-level target status, preregistration-v2 binding, and the four effective
runtime-config hashes. `scientific_ready=true` requires an exact match to the
repository-pinned task/order/config-content/magnitude/`0:100` preregistration,
all four primary tasks, at least 20 independent core-complete pair-v2 groups
per task, and never requires scan or mirror. Considered candidates must form
an ordered prefix of `0:100`;
`not_considered` is legal only as the suffix after the requested stopping target
has actually been reached.  A self-consistent but shortened seed pool is thus
development-only rather than scientific evidence.

Fresh and resumed groups must match the current candidate context exactly,
including preregistration hash, candidate index and runtime-task-config hash.
This fail-closed rule is why r8 and the first pilot3 attempt cannot be recycled
under the new denominator.

The primary estimand is conditional on base, sham, M and G all succeeding for a
candidate seed: this is the **jointly-feasible principal stratum**, not all
random seeds.  Every scientific report must therefore include the complete
candidate denominator, per-branch planner/task failure rates, and
`accepted_core_groups / considered_candidates` acceptance rate.  Pair
manifests detached from their denominator manifest are development-only.

## Legacy rebuild

The read-only rebuild CLI still audits immutable completed raw branches and
writes a new index without replacing `pair_manifest.json` or raw files:

```bash
../.target3d_venv/bin/python \
  scripts/data/generate_robotwin2_matched_interventions.py \
  --rebuild-existing-group /path/to/task/seed_000001 \
  --task-config demo_clean_role_pair_pilot
```

Legacy pair-v1 manifests remain validator-readable for development consumers,
but `main()` requires strict pair v2 plus the current preregistration-v2
candidate context when counting a resumed scientific group. Old
preregistration-v1 pair-v2 groups are likewise development-only.

## Verification

Focused S0/sidecar suite:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  ../.target3d_venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_robotwin2_role_interventions.py \
  tests/test_robotwin_role_sidecar_v2.py
```

Test counts are transient implementation diagnostics, not scientific
evidence. A canonical archive claim additionally requires a fresh
preregistration-v2 / collection-v3 output beginning at r9 or later; historical
r8 and first-attempt pilot3 artifacts do not satisfy that requirement.
