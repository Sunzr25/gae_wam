# GeoBind-WAM matched-intervention collection protocol adjustment

> Date: 2026-08-10 UTC  
> Scope: analysis and protocol decision only; no expert, collector, allowlist, or
> runtime configuration was changed while producing this report.  
> Decision: `put_object_cabinet` is **NO-GO for GeoBind primary collection**.

## Executive decision

1. Preserve the current collection root and all 90 considered task×seed
   identities exactly as they are.  The nine successful groups remain valid
   evidence under the old four-task, 4 cm protocol, but they must not be
   silently migrated into a new denominator.
2. Remove `put_object_cabinet` from the next primary allowlist.  Keep it only as
   a secondary coupled-assembly robustness task.
3. Use `move_pillbottle_pad` as the provisional replacement and
   `place_container_plate` as the preregistered fallback.  Both have a single
   visible object→goal relation, a static goal, and dynamically resolve the
   goal pose after intervention.
4. Treat **2 cm as the engineering prior, not yet the scientific answer**.
   Select among 1/2/4 cm on a disjoint calibration seed set, then freeze the
   smallest magnitude that is both jointly feasible and measurably above the
   sham replanning noise floor.
5. Do not overwrite preregistration-v2 or collection-v3.  After calibration,
   create a new preregistration and a new collection version in a fresh output
   root.  Historical provenance remains immutable.

The physical intervention contract is unchanged:

```text
same task × same seed × matched initial state
    ├── base: official expert replan
    ├── sham: no physical change, official expert replan
    ├── M-shift: move manipuland, official expert replan
    └── G-shift: move goal/partner, official expert replan

scientific eligibility = all four required branches succeed
supervision = Δgeometry → Δexpert action
```

No partial or failed group becomes a training example.

## 1. Preservation and failure-v3 audit

Canonical root:

```text
artifacts/geobind/robotwin_role_pairs_v3_primary_pilot3_r2_20260809
```

Current state:

| state | count |
|---|---:|
| atomically published, scientific-eligible groups | 9 |
| terminal planner/task candidate failures | 80 |
| blocking protocol candidate failures | 1 |
| retryable infrastructure failures | 0 |
| in-progress groups | 0 |

The nine complete groups are:

- `beat_block_hammer`: seeds 1, 3, 5;
- `handover_block`: seeds 0, 1, 2;
- `place_cans_plasticbox`: seeds 0, 1, 2.

For `put_object_cabinet`, candidate seeds 0–77, candidate indices 0–77,
and considered ordinals 1–78 are continuous.  The actual branch orders are
valid prefixes of the preregistered balanced order.  Seed 78–99 were never
considered and must remain an explicit unconsidered suffix, not be reported as
failures.

The seed77 receipt is structurally valid failure-v3 and correctly makes the
old collection fail closed:

```text
format:           robotwin2_geobind_seed_failure_v3
task/seed:        put_object_cabinet / 77
failed branch:    sham_replan
current category: protocol_failure
stage:            official_expert_play_once
final group:      not created
```

Pinned hashes:

| artifact | SHA-256 |
|---|---|
| seed77 failure receipt | `229f1498967f81401bb6efd0ec58ae1a7c8433b03097cb3047aea2e66a80ba2f` |
| progress snapshot | `33dcacb4a73d902bad6388e64e24bbd924e9beb968c5c066bae84dcbbd8e6a4c` |
| collection log | `b4c56a42023dc8e561e2a508636eb62c5afcd74a0a2def4e0e029f0c0860c5f2` |
| preregistration-v2 | `f27983ca38c14b36a7593139a3d49e5c5271e09b4f8464f90352b1ebb89e5272` |

The progress/failure parser test suite passes (`20 passed`).  The lightweight
canonical scan also reports exactly 9 complete, 80 terminal and 1 blocking
state.  Full HDF5-bound raw replay was not rerun in the analysis shell because
that shell lacks `h5py`; this is an environment limitation, not a receipt or
data failure.  The new collection preflight must rerun bound-raw validation in
the collector image before any formal collection starts.

### Failure taxonomy decision

The three top-level dispositions remain sufficient:

| category | candidate disposition |
|---|---|
| `planner_task_failure` | terminal candidate; advance without retry |
| `infrastructure_failure` | abort; same candidate may be retried |
| `protocol_failure` | abort collection until resolved |

Do not add a fourth top-level category.  Add a structured
`failure_subtype`/`failure_reason` in the next receipt format:

- `grasp_pose_unavailable`;
- `motion_plan_failed_unknown`;
- `ik_failed`, only when a typed planner signal proves it;
- `collision_check_failed`, only when a typed planner signal proves it;
- `task_success_check_failed`;
- `expert_exception_unknown`.

Seed77 has a proven call chain:

```text
choose_grasp_pose → (None, None)
grasp_actor       → Action(target_pose=None)
Action.__init__   → AssertionError
```

Scientifically this is a planner/task feasibility failure with subtype
`grasp_pose_unavailable`.  The old receipt must nevertheless remain unchanged.
For future receipts, only a typed exception or a narrow classifier requiring
the exact exception type, message, and trusted call-chain origin may map it to
that subtype.  A generic `except AssertionError` would hide real protocol bugs
and is forbidden.

## 2. `put_object_cabinet` suitability report

### Branch outcomes

Because the current collector stops after the first terminal branch failure,
later branches are reached only after earlier branches succeeded.  The first
table is therefore reach-conditioned and has survivor bias.

| branch | attempted | completed before another branch failed | failed | planner check | task check | protocol |
|---|---:|---:|---:|---:|---:|---:|
| base | 22 | 3 | 19 | 19 | 0 | 0 |
| sham | 23 | 6 | 17 | 14 | 2 | 1 |
| M-shift | 25 | 8 | 17 | 17 | 0 | 0 |
| G-shift | 27 | 2 | 25 | 24 | 1 | 0 |

“Completed” above does not mean reusable data: the containing temporary group
was later rejected and removed.  Only atomically published four-branch groups
are eligible.

The balanced first-position outcomes are less biased:

| branch when attempted first | success / attempts | success rate |
|---|---:|---:|
| base | 2/20 | 10.0% |
| sham | 5/20 | 25.0% |
| M-shift | 2/19 | 10.5% |
| G-shift | 1/19 | 5.3% |

Complete matched groups: **0/78**.  The one-sided 95% upper confidence bound
for the true complete-group probability is approximately 3.77%.

### What can and cannot be assigned as a cause

| requested failure class | evidenced count | interpretation |
|---|---:|---|
| planner failure | 74 | only `plan_success=False` is observed |
| grasp failure | 1 | seed77, proven no feasible grasp pose |
| IK failure | 0 confirmed | may be inside the 74 aggregate failures; cannot infer |
| collision failure | 0 confirmed | may be inside the 74 aggregate failures; cannot infer |
| execution outcome failure | 3 | seed25 sham, seed37 sham, seed54 G |

The 74 aggregate planner failures must be reported as
`motion_plan_failed_unknown`; the discarded temporary trajectories and current
logs do not support a post-hoc IK/collision split.

Unintervened first branches succeed 7/40, while intervened first branches
succeed 3/38.  A diagnostic one-sided Fisher test gives `p=0.177`.  Therefore
the current evidence does **not** justify the claim that 4 cm alone caused a
significant success decrease.  It supports the stronger protocol conclusion
that the task is unusably unstable even before physical intervention.

### Why this is not a clean local relation intervention

The official task is multi-stage:

```text
grasp portable object
→ grasp drawer handle with the other arm
→ execute multiple drawer-opening moves
→ lift object
→ place object inside drawer
```

The current G intervention moves the cabinet assembly, which jointly changes
the handle grasp, opposite-arm IK, collision scene, drawer trajectory,
articulation geometry, and final placement anchor.  A failure cannot generally
be attributed to one local object→goal relation.  The upstream task page also
reports only a 14% Aloha data-generation success rate, which is a useful prior
but not a substitute for our matched denominator
([official task page](https://robotwin-platform.github.io/doc/tasks/put_object_cabinet.html)).

**Decision: `put_object_cabinet` is NO-GO for GeoBind primary collection.**
Retain it only as an explicitly labelled secondary coupled-assembly stress
task; do not resume seeds 78–99 under the old primary run.

## 3. Replacement-task scan

### Provisional primary and fallback

| rank | task | relation | why it fits | expected risk |
|---:|---|---|---|---|
| 1 | `move_pillbottle_pad` | bottle → visible pad | single-arm pick/lift/place; static G; expert reads the current pad functional point after intervention; success check reads current G | low–medium: bottle model variation, 3 cm XY and tight Z success tolerance; upstream 67% generation prior |
| 2 | `place_container_plate` | bowl/cup → visible plate | static G; current plate functional point is read in `play_once`; simple single-arm placement; generous success tolerance | low–medium: two M categories and contact-point variation |
| 3 | `place_empty_cup` | cup → visible coaster | static G; dynamic target lookup; one clear relation | medium: smaller coaster, longer trajectory, grasp contact sensitivity |
| 4 | `place_object_stand` | object → visible stand | short trajectory; target dynamically resolved; upstream page reports a strong 97% generation prior | medium: six object classes, five stands, and a light non-static G may drift during settle/contact |
| 5 | `place_phone_stand` | phone → visible stand | very short, single relation, static target | medium–high: orientation alignment and narrow-slot placement |

`move_pillbottle_pad` is provisionally preferred because its intervention
semantics are the cleanest: M is the pill bottle actor; G is a visible static
pad; and the expert does not use a pre-intervention cached target.  The
upstream implementation is pinned here:
[move_pillbottle_pad.py](https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/envs/move_pillbottle_pad.py).

Recommended role/axis contract for the calibration pilot:

| task | M role | G role | M axis | G axis |
|---|---|---|---:|---:|
| `move_pillbottle_pad` | `task.pillbottle` actor root/FP0 | `task.pad` FP1, moved by pad root | y | x |
| `place_container_plate` | `task.container` root/FP0 | `task.plate` FP0, moved by plate root | y | x |

The local unified archive has 550 successfully published trajectories for
each candidate, but it does not preserve the attempted-seed denominator.  The
official collector keeps trying seeds until it reaches the requested number
of successful episodes.  Thus “550 available successful trajectories” must
not be reported as 550/550 or 100% planner success
([official collection documentation](https://robotwin-platform.github.io/doc/usage/collect-data.html)).

### Explicit rejects for primary collection

| task | reason for rejection |
|---|---|
| `place_mouse_pad` | target pose is cached before G shift; expert follows stale target |
| `move_stapler_pad` | same stale cached-pad target problem |
| `move_can_pot` | virtual beside-pot target is precomputed before intervention |
| `place_shoe` | success check is tied to the original hard-coded target |
| `place_a2b_left/right` | endpoint is a virtual B±13 cm offset and role categories vary |
| `adjust_bottle` | no independent visible G |
| cabinet/microwave/stack/ranking/basket-lift tasks | articulation, multi-stage interaction, or multiple coupled object relations |

These are not failures of RoboTwin as a benchmark.  They are mismatches with
the narrow causal estimand required by the primary GeoBind collection.

## 4. Magnitude-selection experiment

### Why 4 cm is no longer a default

The desired magnitude is the smallest displacement that produces an expert
response distinguishable from sham replanning while preserving four-branch
joint feasibility.  Larger is not automatically better: it can cross arm or
grasp-mode boundaries and turn a local response into a different task mode.
Conversely, 1 cm may be visually and action-wise indistinguishable from planner
noise.

The provisional ordering is therefore:

```text
2 cm = engineering prior / centre arm
1 cm = lower-dose candidate
4 cm = upper-dose candidate and compatibility reference
```

The final value is selected from data, under a rule frozen before collection.

### Calibration design

Use a fresh development root and eight fixed calibration seeds per task.  The
calibration task set contains the three retained tasks plus both replacement
candidates:

```text
beat_block_hammer
handover_block
place_cans_plasticbox
move_pillbottle_pad
place_container_plate
```

For each task×seed, start every branch from an independently reconstructed but
fingerprint-matched initial scene and run these eight branches:

```text
base
sham_replan
M-shift 1 cm
G-shift 1 cm
M-shift 2 cm
G-shift 2 cm
M-shift 4 cm
G-shift 4 cm
```

The eight branch positions must be balanced across seeds.  A terminal failure
at one magnitude does not make later diagnostic branches disappear: continue
the other preregistered branches in fresh environments, while keeping the
failed magnitude-group ineligible.  Protocol or infrastructure failures still
abort/fail closed.  This removes the survivor bias seen in the cabinet audit
without relaxing four-branch eligibility or publishing partial groups.

This produces:

- 40 independent task×seed calibration bundles;
- 320 branch attempts;
- up to 120 magnitude-specific base+sham+M+G comparisons.

Calibration seeds may be used to choose the task/magnitude, but must not be
used as confirmatory evidence or silently enter the final denominator.

### Measurements

For task×seed `i`, magnitude `d`, and branch `k`, retain the existing 16-step,
offset-one normalized action response:

\[
R_{i,k,d}=\operatorname{RMS}\left(
  \frac{a^{1:17}_{i,k,d}-a^{1:17}_{i,base}}{\sigma_{official}}
\right),
\qquad
\Delta_{i,k,d}=R_{i,k,d}-R_{i,sham}.
\]

Report, separately for every task and magnitude:

1. marginal base, sham, M and G success with attempted denominators;
2. full four-branch eligibility rate;
3. failure category and proven subtype;
4. immediate requested displacement and post-settle measured displacement;
5. `R_sham`, `R_M`, `R_G`, `Δ_M`, and `Δ_G`;
6. M/G direction and arm-assignment/mode-switch diagnostics;
7. trajectory length and planner wall time.

G at frame 0 remains a planning-locality diagnostic, not a required positive
signal, because the official expert may not query the placement goal during
its first primitive.  M is the positive signal gate.

Use the existing physical tolerance rule at each dose rather than a fixed
percentage-only threshold:

```text
axial tolerance   = max(1 mm, 5% of requested magnitude)
off-axis tolerance= max(1 mm, 2.5% of requested magnitude)
```

### Frozen selection rule

A task is eligible as the replacement only if, across its eight calibration
seeds:

- base success ≥ 6/8;
- sham success ≥ 6/8;
- no protocol failure;
- at least one magnitude yields ≥ 5/8 complete four-branch groups;
- all accepted groups pass exact/intervention and nuisance-state audits.

Among feasible magnitudes, select the **smallest** `d` satisfying both:

- the median M response exceeds the pooled task-specific sham noise floor;
- `Δ_M(d) > 0` in at least 80% of its complete groups.

Use 2 cm when it passes.  Use 1 cm only if it independently clears the action
gate; use 4 cm only if 1/2 cm are below noise and 4 cm remains jointly stable.
If no magnitude passes, reject the task rather than weakening the gate.

This screen is a model/protocol selection exercise, not a significance claim.
The selected task and magnitude are frozen before the disjoint formal pilot.

## 5. Required protocol/version update after calibration

Historical files must not be edited in place.  In particular, do not overwrite:

- `configs/eval/geobind_robotwin_candidate_preregistration_v2.json`;
- any failure receipt under the current artifact root;
- the current `progress.json` or candidate denominator;
- any existing pair-v2 manifest.

After calibration chooses the replacement and magnitude, implement:

1. a new magnitude-calibration preregistration for the eight-branch screen;
2. `geobind_robotwin_candidate_preregistration_v3.json` for the frozen formal
   four-task/four-branch protocol;
3. a new collection format/version and a fresh artifact root;
4. a new primary task allowlist replacing cabinet;
5. task-specific role locators and axes for the chosen replacement;
6. runtime config and source hashes for all four tasks;
7. typed `failure_subtype` fields while retaining the three dispositions;
8. all-branch diagnostic attempt semantics for calibration only;
9. deterministic 8-GPU task×seed sharding and one fail-closed denominator
   merger;
10. disjoint calibration and confirmatory candidate seed pools.

The formal protocol remains exactly four required branches.  No expert action
is altered, no action label is synthesized, no failed branch is skipped, and
no partial group is published.

## 6. Treatment of the existing nine groups

The nine groups are not damaged and must not be deleted.  They bind:

- preregistration-v2 SHA;
- the old four-task scope hash that includes cabinet;
- the 4 cm intervention;
- their original candidate indices and runtime task-config identities.

If either task scope or magnitude changes, these groups cannot be inserted
into the new formal collection denominator.  Preserve them in their current
root as:

```text
old-protocol canonical pilot / development evidence
```

Permitted uses are collector regression tests, frozen-cache debugging, and
clearly labelled auxiliary training experiments.  They are not part of the
new confirmatory population.  The new four-task protocol must collect fresh
groups in a fresh root.

## 7. Next execution plan, size, and resources

### Phase A — code/preflight, no rollout

- add the calibration manifest and two replacement role schemas;
- add subtype-aware failure receipts without rewriting history;
- add complete diagnostic branch accounting and 8-way sharding;
- unit-test ordering, denominator merge, task roles, magnitude tolerance, and
  fail-closed publication;
- run source/config/asset and one-branch dry preflight.

Expected time: under 30 minutes on one card/CPU if no simulator rollout is
started.  This is the only phase suitable for the currently available single
card.

### Phase B — 1/2/4 cm calibration

- 5 tasks × 8 seeds = 40 bundles;
- 8 branches per bundle = 320 branch attempts;
- choose one replacement and one common magnitude with the frozen rule.

Estimated cost: roughly 48k expert frames before failures, 8–16 single-GPU
hours, or about 1.5–3.5 hours wall time with eight independent GPU shards,
plus queue time.  Expected retained disk is approximately 20–35 GB depending
on success and video size.  Reserve at least 40 GB on the shared filesystem.

**This exceeds the user's 30-minute single-card rule and must be submitted as
an 8-GPU job; it will not be started interactively by the agent.**

### Phase C — disjoint formal pilot

After freezing task, magnitude, axes, directions and hashes:

- four primary tasks;
- target 8 eligible groups per task = **32 scientific-eligible groups**;
- preregister at most 24 candidate seeds per task for this pilot;
- report every considered candidate and every branch failure;
- stop only on the preregistered target or candidate-pool exhaustion.

Estimated cost: 128 successful branch rollouts plus failed candidates, around
2–4 hours on eight GPUs and approximately 12–20 GB retained disk.  This also
requires user submission to the 8-GPU queue.

### Phase D — formal expansion

Only if Phase C passes the reliability and action-response audit:

- expand to the preregistered paper-scale target, e.g. 20 eligible groups per
  task;
- build the collection manifest from validated groups and the complete
  denominator ledger;
- then generate GeoBind training caches.

The go/no-go checkpoints are therefore:

```text
cabinet NO-GO
→ code/preflight
→ 1/2/4 cm calibration
→ freeze replacement + magnitude
→ fresh 32-group formal pilot
→ response/reliability audit
→ paper-scale expansion
```

## Final answers

1. **Current nine groups:** preserve immutably as old-protocol canonical pilot
   evidence; do not merge into a changed task/magnitude denominator.
2. **Cabinet:** abandon for primary collection; retain only as secondary
   coupled-assembly stress.
3. **New task:** provisionally `move_pillbottle_pad`, with
   `place_container_plate` as the only fallback entering the same calibration.
4. **New magnitude:** 2 cm is the current recommendation/prior; final selection
   must come from the preregistered 1/2/4 cm screen.
5. **Next formal pilot:** 32 eligible groups, eight per frozen primary task,
   after a 40-bundle calibration screen.
6. **Resources:** calibration and formal pilot both exceed 30 minutes on one
   GPU and must use the user-submitted 8-GPU queue; reserve about 40 GB before
   calibration and another 20 GB before formal pilot.

## 8. Calibration implementation and release evidence (2026-08-10)

Phase A is now implemented without modifying the official RoboTwin expert or
rewriting any historical collection artifact.

### Frozen calibration entry points

- preregistration:
  `configs/eval/geobind_robotwin_magnitude_calibration_v1.json`
  (`sha256=62c9af9d13ad6dbbf03d02591d00f54f3b838cbf33c10a3251e69530885ac7d8`);
- collector: `scripts/data/generate_robotwin2_geobind_calibration.py`;
- eight-worker launcher:
  `scripts/data/run_robotwin2_geobind_magnitude_calibration_8gpu.sh`;
- fail-closed shard merger:
  `scripts/analysis/merge_geobind_magnitude_calibration.py`.

The collector uses five tasks, seeds 0--7, and the eight frozen branches per
task×seed. Global bundle ordinal modulo worker count assigns whole bundles;
no task×seed is split across GPUs. Branch position is rotated by a deterministic
eight-position Latin schedule. Each branch uses a fresh environment and an
independent official `play_once(need_plan=true)` invocation.

Planner/task failure is terminal for only that preregistered branch and the
remaining diagnostic branches are still attempted. Infrastructure failure
aborts the shard but is retryable in the same versioned root. Protocol failure
blocks that root. Atomic raw publication, receipt-before-manifest crash-window
reconciliation, orphan-private-temporary recovery, append-only logs, and a
single-root `flock` prevent silent retry, overwrite, or concurrent publication.

The merger reopens every HDF5/trajectory/sidecar product and validates:

- exact preregistered branch identity and protocol-v2 provenance;
- canonical task/seed/branch path and unique artifact binding;
- exact requested/measured magnitude with magnitude-dependent tolerances;
- matched initial scene, nuisance invariants and unique expert plan IDs;
- every historical failure receipt, not only the final attempt;
- exact 40-bundle / 320-branch-slot shard union with no duplicate or omission.

All calibration artifacts remain `scientific_evidence=false`. The merge first
reports feasibility and failure taxonomy; final task/magnitude selection remains
pending the preregistered action-response audit. The old nine groups remain in
their old root and are never admitted into this denominator.

### Verification evidence

- `103 passed` across calibration, role-sidecar, physical-intervention and
  progress-contract tests;
- Python compilation and launcher shell syntax pass;
- current one-GPU image preflight is `ready=true` for all five task sources,
  assets, role-schema/config hashes, CUDA, cuRobo and ffmpeg;
- deterministic schedule test proves 40 unique bundles, exactly five per worker
  for eight workers, and all 320 branch slots;
- write/read resume, CLI shard-identity drift, orphan planner/infrastructure
  receipts, receipt tampering, raw/state misbinding, output path traversal and
  concurrent-root locking are covered fail-closed.

A real `move_pillbottle_pad/seed0` smoke also exercised physical branches:

- base: complete, 143 frames;
- G-shift 2 cm: complete, 143 frames, measured axial displacement
  `0.0199999958 m`, zero off-axis displacement, matched initial scene/nuisance;
- M-shift 2 cm: intervention passed geometry checks but the official rollout
  failed, correctly recorded as
  `planner_task_failure/motion_plan_failed_unknown` at
  `planner_success_check`, with no partial raw branch published and no retry.

This result is not a task/magnitude decision; it is exactly why the 8-seed
calibration denominator is required. `place_container_plate` physical branches
will be exercised by the calibration itself. Per-attempt planner wall time is
not part of the frozen selection gate and is not currently a bound metric.

### User-submitted eight-GPU collection

The default output is a fresh, currently unused root:

```text
artifacts/geobind/geobind-magcal-v1-tasks5-seeds0-7-20260810-r1
```

Submit:

```bash
cd /data/user/mask3dimagewam/maskimagewam
NUM_GPUS=8 bash scripts/data/run_robotwin2_geobind_magnitude_calibration_8gpu.sh
```

The launcher performs all eight worker-local preflights before any rollout,
then collects, resumes safely if the same command is submitted after a genuine
infrastructure interruption, and merges only after every shard reaches a
terminal state. Do not submit the same `CALIBRATION_ID` concurrently; the lock
will reject the second job. Expected wall time is 1.5--3.5 hours after queueing,
with 20--35 GB retained and a 40 GiB free-space gate.

### Scheduler dependency correction after the first submission

The first 8-GPU submission stopped at shard-0 preflight before creating any
rollout or shard manifest. The shared venv had been created with
`--system-site-packages`: the login image supplied `lxml` from `/opt/conda`, but
the scheduler image did not. Consequently `yourdfpy`, used by cuRobo's URDF
parser, raised `ModuleNotFoundError: lxml`.

`lxml==6.1.1` is now installed inside the shared project venv and pinned in
both `scripts/setup/requirements-target3d-no-torch.lock` and the `robotwin`
project extra. The launcher also performs an isolated dependency-origin probe
and rejects `lxml` resolved outside that venv. With external `PYTHONPATH` and
user-site disabled, the complete five-task preflight is now `ready=true`.
No image rebuild is required; resubmitting the same command/root preserves and
appends the first preflight log while starting from an empty scientific state.
