# Future–Action Targeted Replay: Phase-Balanced Smoke

This is a pipeline smoke, not a paper-level statistical result. No full-320 replay was generated or run.

## Protocol

- Identities: 32 across 4 tasks; paired model runs: 64.
- Sampling uses only demonstration target displacement, robot–target contact, target velocity, and 16-step effect magnitude.
- Per task: 2 approach/no-effect, 2 contact-onset, 2 active-manipulation, and 2 placement/late-effect states.
- Pre-registered nonzero physical demo effect: 24/32 (75.0%).
- Primary metric is all-sample 2D closure; 3D errors are reported only when the predicted-visual V1 teacher is valid with confidence >= 0.5.

## Execution contracts

| Contract | Result |
|---|---:|
| Temporal horizon | 16 actions |
| Action-equivalence max / mean abs error | 0.00000000 / 0.00000000 |
| Snapshot state / RGB restore max error | 0.00000000 / 0 |
| Open-loop repeat state / RGB max error | 0.00000000 / 0 |
| Demo profile vs replay translation max error (m) | 0.0007898371 |
| Independent-replay translation tolerance (m) | 0.001000 |
| Paired model start-pose / current-RGB max error | 0.0000000000 / 0 |

## Phase and validity summary

Identity phase distribution: `{'active_manipulation': 8, 'contact_onset': 8, 'no_effect_approach': 8, 'placement_late_effect': 8}`.

Across 64 model runs, 2D valid: 63/64 (98.4%); V1 3D teacher valid: 13/64 (20.3%); 3D high-confidence valid: 10/64 (15.6%).

## Three consequence errors

Lower is better. 2D values are normalized view-space errors; 3D values are metres on the high-confidence subset.

| Model | E_visual 2D | E_action 2D | E_closure 2D | E_visual 3D | E_action 3D | E_closure 3D |
|---|---:|---:|---:|---:|---:|---:|
| imagewam | 0.13637 | 0.03345 | 0.12244 | 0.21171 | 0.01343 | 0.21212 |
| geoeffect | 0.13838 | 0.03872 | 0.14358 | 0.18914 | 0.02209 | 0.18490 |

## Four-quadrant counts

- ImageWAM: `{'Q3_visual_bad_action_good': 3, 'Q4_visual_bad_action_bad': 3, 'Q1_visual_good_action_good': 4}`
- GeoEffect: `{'Q3_visual_bad_action_good': 4, 'Q2_visual_good_action_bad': 2, 'Q4_visual_bad_action_bad': 2, 'Q1_visual_good_action_good': 2}`

## Preliminary paired trend

This 32-identity smoke is too small for a paper claim. GeoEffect-minus-ImageWAM paired deltas are:

- `e_visual_2d`: n=31, mean delta=0.00620, median delta=-0.00059, GeoEffect lower in 17 pairs.
- `e_action_2d`: n=32, mean delta=0.00527, median delta=0.00167, GeoEffect lower in 11 pairs.
- `e_closure_2d`: n=31, mean delta=0.02552, median delta=0.00220, GeoEffect lower in 12 pairs.
- `e_visual_3d_l2_m`: n=4, mean delta=-0.00147, median delta=-0.00145, GeoEffect lower in 3 pairs.
- `e_action_3d_l2_m`: n=4, mean delta=0.00030, median delta=0.00000, GeoEffect lower in 1 pairs.
- `e_closure_3d_l2_m`: n=4, mean delta=-0.00014, median delta=-0.00121, GeoEffect lower in 3 pairs.

## Goal task08 predicted-visual 3D outlier audit

The largest phase-smoke Goal task08 predicted translation is 0.15505 m for `gae_wam/libero_goal__task08__no_effect_approach__s2`.

- Teacher valid: `True`; confidence: `0.70224`; high-confidence gate: `True`.
- Predicted mask valid/confidence: `[True, True]` / `[0.5586206912994385, 0.8827838897705078]`.
- Contact sheet: `/data/user/mask3dimagewam/maskimagewam/artifacts/future_action_targeted_replay/v2_phase_balanced/smoke/contact_sheets/imagewam__libero_goal__task08__no_effect_approach__s2.png`.

The previously observed 12.89 cm Goal-task08 outlier was not rejected because V1 independently reconstructed current and predicted endpoint visual-hull centroids, then subtracted them. Both hulls had valid two-view support and mask-derived confidence 0.711, so validity and confidence passed even though the pair was semantically wrong. The cycle check was disabled (`three_d_cycle_enabled=0`), and V1 confidence measured within-frame hull support rather than temporal translation correctness. This is why 3D remains a high-confidence-subset diagnostic here, not an all-sample primary metric.

## Contact sheets

All 64 sheets are under `artifacts/future_action_targeted_replay/v2_phase_balanced/smoke/contact_sheets`. Each shows target masks, centroids, effect arrows, `e_visual/e_exec/e_demo`, and all three errors.

## Gate

TEMPORAL_HORIZON_VERIFIED

ACTION_EQUIVALENCE_VERIFIED

SNAPSHOT_RESTORE_VERIFIED

EFFECT_COORDINATES_VERIFIED

PIPELINE_READY_FOR_FULL_320

PHASE_BALANCED_SMOKE_COMPLETE

FULL_320_NOT_STARTED

WAITING_FOR_USER_APPROVAL
