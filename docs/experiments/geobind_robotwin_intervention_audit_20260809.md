# GeoBind RoboTwin matched-intervention scientific audit

> Date: 2026-08-09 UTC
> Decision: development signal is positive; legacy and intermediate artifacts
> are **NO-GO for 20-seed scientific expansion**. Expansion requires fresh
> pair-v2 data under candidate preregistration v2, bound to a collection-v3
> denominator ledger.

## Current canonical version boundary

The scientific contract is the tuple:

- pair format `robotwin2_geobind_matched_intervention_v2`;
- preregistration format
  `robotwin2_geobind_candidate_preregistration_v2`;
- collection format
  `robotwin2_geobind_matched_intervention_collection_v3`.

The preregistration file is
`configs/eval/geobind_robotwin_candidate_preregistration_v2.json`, with raw
SHA-256
`f27983ca38c14b36a7593139a3d49e5c5271e09b4f8464f90352b1ebb89e5272`.
In addition to the task/seed/order/magnitude contract, it freezes the merged
runtime configuration independently for every primary task:

| task | merged runtime config SHA-256 |
|---|---|
| `beat_block_hammer` | `511f4b70ee50751ad83eb104bc6a3c923fc8ee940b5076c1366d4a531117a111` |
| `handover_block` | `9f35fbe38005c9378c347664fcbea922f6a92a04d211116d0d4f69d44ce29798` |
| `place_cans_plasticbox` | `aaa50e178fb327a20d613d4875aa49d309877f33269db71a05f72e3108c5f68c` |
| `put_object_cabinet` | `dc0e15649011c28dff7e7e95f3abc6a58c1b9590bec81cca7087654b7ee4c98d` |

It also freezes a type-aware failure policy: planner/task failure is a
terminal candidate outcome followed by candidate advance; infrastructure
failure aborts the run and permits retry of the same candidate; protocol
failure aborts the collection until the protocol defect is resolved.

The r8 beat smoke and the first `primary_pilot3` attempt were produced under
candidate preregistration v1. They remain useful historical camera-sync and
development diagnostics, but they cannot be reused, resumed, merged, or cited
as canonical evidence under this contract. Canonical collection restarts at
r9 (or later) in a new output directory.

## What the current data actually supports

The defensible estimand is an **Initial-State Layout Response**:

\[
R_{i,k}=\operatorname{RMS}\left(
\frac{a^{1:17}_{i,k}-a^{1:17}_{i,base}}{\sigma_{official}}
\right),\qquad
\Delta_{i,k}=R_{i,k}-R_{i,sham},
\]

where `i` is a task×seed and `k` is an observable M- or G-shift.  At frame 0,
camera calibration, robot qpos, action history and non-target roles are still
matched.  The current action target `joint_action[1:17]` is consistent with the
official RoboTwin convention `action[t] == observation.state[t+1]`.

The current two-group development values are:

| task×seed | sham | M-shift | G-shift | actor-x stress |
|---|---:|---:|---:|---:|
| beat_block_hammer×1 | 0.00136 | 0.01924 | 0.00797 | 0.37366 |
| handover_block×0 | 0.00000 | 0.43908 | 0.00429 | 0.30214 |

These are normalized 16-step RMS values.  They justify continuing the method
probe, but two task×seed units do not support a paper claim or confidence
interval.

## Implemented frame-0 audit contract

The executable audit is
`scripts/analysis/audit_robotwin_expert_pair_response.py`.  Scientific mode
accepts only the canonical `pair_manifest.json` with matched-intervention v2,
role-sidecar v2 provenance, and digest-bound enumerated nuisance snapshots.  A v1 or
`pair_manifest.rebuilt_v2.json` artifact is rejected unless
`--development-allow-v1` is passed; even then the report is explicitly
`scientific_canonical=false` and cannot produce a scientific-ready decision.

For every completed branch pair, the primary row must be the explicit
`frame_index==0` anchor after the common settle and before the rollout action.
The audit reads exactly `joint_action/vector[1:17]`.  Its persisted-observation
cross-check verifies:

- every declared frame-0 RGB stream exists, decodes, and has the same shape;
- base and sham RGB bytes agree, while physical M/G RGB bytes are allowed (and
  expected) to change;
- camera names, intrinsics, extrinsics and cam-to-world transforms agree;
- the full left/right qpos in the bound simulator snapshot agrees outside the
  intervention allowlist;
- persisted `joint_action/vector[0]`, left/right EEF poses and gripper states
  agree across branches;
- the pre-operation enumerated nuisance snapshot is identical and the
  post-settle nuisance diff changes only declared target actors or virtual
  target state.

Missing qpos/camera/model-identity hashes or a missing allowlist audit fails
closed.  The auditor does not infer or manufacture them from a partial v1
sidecar.

M and G remain separate paired estimands.  For the scalar noise-floor test it
reports

\[
R_{i,k}-R_{i,sham}
=\operatorname{RMS}(a_{i,k}-a_{i,base})
-\operatorname{RMS}(a_{i,sham}-a_{i,base}).
\]

No M/G pooling and no division by sham are computed.  A task-stratified
task×seed bootstrap is explicitly unavailable below eight independent groups.
The per-dimension and left/right-arm energy diagnostic instead uses the
controlled vector residual

\[
(a_{i,k}-a_{i,base})-(a_{i,sham}-a_{i,base})
=a_{i,k}-a_{i,sham}.
\]

Its RMS is descriptive and is not a significance test because it is
non-negative by construction.  A largest-dimension energy fraction above 0.8
is reported as an IK-mode-concentration warning and task×kind sensitivity
diagnostic.  It neither removes a sample nor independently changes the hard
GO/NO-GO decision.

There is one important asymmetry in the frame-0 decision rule.  The official
RoboTwin experts plan one primitive at a time.  At rollout frame 0, the native
16-step target normally belongs to the first grasp primitive; in several tasks
the final goal actor is not queried until a later primitive is planned.
Consequently, a positive sham-subtracted frame-0 **M-shift** response is the
input-data hard gate, while the frame-0 **G-shift** response is a separately
reported planning-locality diagnostic with no required sign.  A small G value
at frame 0 is not evidence that goal geometry is useless.  Goal value must be
tested by the final policy's G-token ablation in closed-loop rollouts.  Later
expert G rows remain trajectory-total-effect auxiliaries and are never
relabelled as local causal responses.

The current beat-block development group illustrates the distinction:

| kind | base-relative normalized RMS | controlled physical-sham RMS | top-dimension energy |
|---|---:|---:|---:|
| M-shift | 0.01924 | 0.01973 | 0.607 |
| G-shift | 0.00797 | 0.00669 | 0.340 |

Only M/G/sham appear in the primary section.  Actor-x is emitted in a separate
optional stress section, and `scan_object` virtual G is always
`primary_eligible=false`.  All later progress-aligned rows are emitted as
`trajectory_total_effect`; their `action_chunk_crosses_event` status is
preserved and local-Jacobian interpretation is explicitly forbidden.

The canonical requested physical displacement is exactly **4 cm** along the
pre-registered task-specific axis; the post-settle measured delta is retained
and tolerance-audited.  A different request is a separately versioned
development protocol, not another row in the same scientific gate.
For `beat_block_hammer`, the x-axis G shift can cross the workspace midline and
change the selected arm.  Such seeds remain auditable but must be reported as
an `assignment-switch` subgroup rather than pooled into a single local-effect
interpretation.

Canonical v2 usage is:

```bash
python scripts/analysis/audit_robotwin_expert_pair_response.py \
  --pair-manifest /path/to/task/seed_XXXXXX/pair_manifest.json \
  --collection-manifest /path/to/collection_manifest.json \
  --dataset-stats /path/to/robotwin/dataset_stats.json \
  --output /path/to/initial_state_layout_response_audit.json
```

Repeat `--pair-manifest` for the exact accepted pair set bound by the collection
manifest.  Add `--require-scientific-ready` only for the complete formal gate.
Omitting `--collection-manifest` makes the result development-only.  Old data
also requires `--development-allow-v1`; that switch permits diagnostics, not a
scientific-ready decision.

## What the current data does not support

After rollout begins, treatment changes EEF pose, contacts, grasp mode, object
orientation, joint configuration and history.  A later-phase matched row is
therefore the **total trajectory effect of the initial layout intervention**,
not a local current-edge effect or `∂a/∂r_e`.

For handover M-shift, one aligned later event has about 9.9 cm left-EEF position
difference and 1.565 rad orientation difference.  About 96.3% of its normalized
action energy is concentrated in one left-wrist angle, consistent with an
IK/grasp-mode switch.  The large response is real, but its local-edge causal
interpretation would be wrong.

Phase-specific causal claims would require cloning the same simulator state at
each phase anchor, changing one role edge, and replanning the same primitive.
Semantic progress alignment alone cannot remove post-treatment divergence.
`phase_progress` itself is computed retrospectively from the full completed
rollout.  It is auxiliary alignment metadata only: it is never a real-time
policy input and never a primary causal covariate.

The accepted analysis population is also conditional.  A task×candidate-seed
enters the primary paired archive only when base, sham, M and G all complete
successfully.  The estimand therefore applies to this **jointly-feasible
principal stratum**, not unconditionally to all random seeds.  Scientific
reporting must bind the pair manifests to the collection candidate denominator
and report per-branch failure rates and the acceptance rate.  A set of accepted
pairs without that denominator is development evidence only.

The denominator is not defined by the finished collection itself. It is
pinned outside the output directory by
`configs/eval/geobind_robotwin_candidate_preregistration_v2.json` (four ordered
tasks, ordered seeds `0:100`, exact 4 cm shift, protocol ID, and the four
effective runtime-config hashes listed above). Every fresh/retry attempt and
v2 terminal receipt binds that file's SHA plus its candidate index and runtime
task-config identity. Collection-v3 validation requires considered seeds to
be a contiguous prefix and allows an unconsidered suffix only after the
stopping target is reached. Consequently deleting early failures,
substituting configuration content under the same config name, or recomputing
an internally consistent smaller denominator cannot produce scientific READY.

## S0 protocol defects in v1

1. `handover_block.play_once` has seven `move` calls, while sidecar v1 defines
   six events.  Silent clamping merges giver retreat and final placement.
2. Roughly half of the handover 16-step chunks cross an event boundary, so the
   chunk cannot be attributed only to its start phase.
3. Physical branches run an additional roughly 2500-step `check_stable()` after
   intervention; base and sham do not receive the matched no-op settle.
4. A failed candidate is retried on resume even though a receipt exists.  With
   a nondeterministic planner, this becomes implicit retry-until-success.
5. Branch order is fixed as base→sham→M→G→actor-x stress, confounding branch
   kind with warm-up/order effects.
6. The recorded scene fingerprint omits enumerated actor orientation/articulation,
   object model IDs, complete robot qpos and camera calibration.
7. The old pooled physical/sham ratio is unstable when sham is zero, mixes M/G,
   double-counts each seed in the numerator, and can be dominated by one IK
   dimension.

## Benchmark task correction

`scan_object` is not a suitable primary collection task
([official task page](https://robotwin-platform.github.io/doc/tasks/scan_object.html)):

- the official Aloha-AgileX generation success rate is about 4%;
- seed 5 demonstrated base/sham/M/G success but mirror planning failure, so an
  all-five completeness rule discards useful core pairs;
- its G-shift changes two unrendered virtual staging poses.  An RGB policy
  cannot observe that hidden 4 cm intervention.

Primary tasks are now:

1. `beat_block_hammer`;
2. `handover_block`;
3. `put_object_cabinet`;
4. `place_cans_plasticbox`.

`put_object_cabinet` requires a task-specific interpretation: moving G moves
the cabinet root together with its articulated drawer/part and receptacle
geometry.  It is a **coupled receptacle-assembly intervention**, not evidence
for changing one isolated G edge.

The fourth task retains two manipulands and a visible physical container goal,
with a much higher official expert success rate.  `scan_object` remains a hard
evaluation or oracle-only hidden-state diagnostic.  The current actor-x layout
swap remains a non-core arm-assignment stress test; it is not a workspace-wide
mirror or SE(3) equivariance intervention.

## Required canonical contract before new data

- seven explicit handover events, raw move index, no silent clamp, and recorded
  16-step event sequence/crossing status;
- exactly one matched post-operation settle for every branch;
- pre-operation and post-settle enumerated nuisance snapshots, with a machine-checked intervention
  allowlist and post-settle measured role delta;
- deterministic task×seed balanced branch order recorded before execution;
- terminal scientific failure receipts and explicit candidate denominators;
- core completeness based on base/sham/observable M/G; actor-x stress may fail
  without discarding the core group;
- primary causal rows restricted to the initial anchor; later rows explicitly
  tagged as trajectory-total-effect auxiliaries;
- per-task and per-kind sham-subtracted responses, paired seed bootstrap or
  exact permutation intervals, per-dimension energy, and acceptance rates.
- the exact canonical 4 cm displacement, plus explicit `assignment-switch`
  and coupled-assembly subgroup labels where applicable.

After the preregistration-v2 / collection-v3 tests pass, restart in a fresh r9
or later directory, collect only 3--5 seeds per task, and re-audit. Expand to
20 independent seeds per task and intervention only after that gate passes.
Neither r8 nor the first pilot3 directory contributes accepted groups or
failure-denominator rows to the restarted collection.
