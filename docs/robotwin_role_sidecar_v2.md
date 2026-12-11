# RoboTwin role sidecar v2

`robotwin2_role_sidecar_v2` is the scientific GeoBind role/event contract.  It
must be stored under `role_sidecar_v2/` and paired with
`assignment_provenance=role_sidecar_v2_explicit_dynamic_semantic_assignment`.
Legacy v1 files remain development-only; changing only a filename or format
field does not upgrade them.

## Why v2 exists

The old capture path bounded every `task.move` index to the registered range.
Consequently, an extra upstream move was silently merged into the final event.
The official `handover_block.play_once` has seven, not six, top-level moves:

| raw move | phase | event |
|---:|---|---|
| 0 | acquire | `first_arm_grasp` |
| 1 | transport | `first_arm_lift` |
| 2 | handover | `move_to_transfer_pose` |
| 3 | handover | `receiver_grasp` |
| 4 | handover | `giver_release` |
| 5 | handover | `giver_retreat` |
| 6 | release | `place_on_target` |

Move 5 is the giver's independent upward retreat.  Move 6 simultaneously sends
the giver home and lets the receiver place the object.  They are distinct
events because their active arm/goal relation and action response can differ.

## Fail-closed rollout contract

- `capture_role_frame` preserves `raw_move_index`; it never clamps it.
- v2 maps `raw_move_index` one-to-one to `event_index`.
- A negative or extra move index raises before the move is executed.
- Final array validation requires the raw indices to be monotonic and to cover
  the complete registered event sequence exactly.  Missing or reordered events
  cannot be written as a complete sidecar.
- The manifest binds the ordered event table with
  `move_event_schema_version` and `move_event_schema_sha256`, and records
  `observed_raw_move_indices` plus `rollout_event_schema_validated=true`.
- `role_schema_sha256` binds the complete static v2 role schema.  The matched
  collector's outer `role_schema_hash` must include this v2 schema, so a v1
  branch cannot be mixed into a v2 scientific group.

This deliberately means an upstream expert edit breaks collection until its
semantic event schema is reviewed.  It must not be absorbed into a nearby event.

## 16-step anchor event context

The action contract is unchanged: offset 1, horizon 16, native target
`joint_action[t+1:t+17]`, with no tail padding.  v2 adds annotations only:

- `action_chunk_event_index[F,16]`: event of each native target row; unavailable
  tail positions are `-1`;
- `action_chunk_complete[F]`: whether all 16 target rows exist;
- `action_chunk_crosses_event[F]`: whether a complete target chunk leaves the
  observation event;
- `action_chunk_event_transition_count[F]`: number of event changes from the
  observation through its 16 targets, or `-1` for incomplete anchors.

`build_action_chunk_event_context(...)` constructs these arrays and rejects a
different horizon/offset.  `scientific_anchor_event_context(...)` returns a
human-readable audit for one frame.  These fields let the collector either
stratify, report, or exclude cross-event anchors later without changing action
targets after seeing results.

`phase_progress` and its quantized `progress_bin` are computed retrospectively
from the number of observations in each event after the rollout has completed.
They are **post-hoc auxiliary alignment metadata** only.  They must never be
presented as a real-time policy input or as a primary causal covariate; later
progress-aligned comparisons remain total trajectory effects.

At frame 0, only a positive sham-subtracted M-shift response is a hard signal
gate.  G-shift is a no-sign planning-locality diagnostic because the official
expert plans one primitive at a time.  The final value of goal geometry must be
tested with a closed-loop policy G-token ablation rollout.

## Primary visible-goal task

`place_cans_plasticbox` is included as a primary clean benchmark task.  It has
two independent manipulands (`object1`, `object2`), two visible plastic-box
functional-point goals (FP1, FP0), and the exact seven upstream moves:
dual grasp, dual lift, left placement, left retreat, right placement plus left
return, right retreat, and right return.  The official expert fixes object1 to
the left arm and object2 to the right arm, so v2 exports that assignment without
inferring it from changing coordinates.  Its registered interventions are
`M_SHIFT(object1)`, `G_SHIFT(plasticbox)`, and a mirror of all three scene
actors.  `scan_object` remains available as a hard/oracle-only role schema; the
collector must define the scientific primary task set explicitly rather than
treating every supported sidecar task as primary.

## Scientific intervention interpretation

The canonical v2 M/G requested displacement is exactly **4 cm** along the
pre-registered task-specific axis; collection records the measured post-settle
delta separately.  Other requested magnitudes require a separately versioned
development protocol.

- `put_object_cabinet` G translates the cabinet root together with its
  articulated drawer/part and receptacle geometry.  This is a coupled
  receptacle-assembly intervention, not a single-edge G intervention.
- `beat_block_hammer` G translates along x and can cross the workspace midline,
  inducing an active-arm assignment change.  These seeds must be labeled and
  reported as an `assignment-switch` subgroup.

Downstream primary paired analyses condition on base, sham, M and G all
succeeding.  This jointly-feasible principal stratum must be accompanied by the
complete candidate denominator, per-branch failure rates and acceptance rate;
accepted sidecars alone do not establish the sampling population.
