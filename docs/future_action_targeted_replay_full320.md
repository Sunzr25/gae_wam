# Future–Action Targeted Replay: Full 320

The primary identities were frozen using demonstration-only physical signals before either model was evaluated.

## Protocol

- Identities: 320 across 40 tasks; paired runs: 640.
- Manifest status: `frozen_not_executed`; sampling rule: `40 tasks x 4 demo phases x 2 states`.
- Per task: two states from each of approach/no-effect, contact-onset, active-manipulation, and placement/late-effect.
- Primary metric: all-sample 2D consequence closure. 3D is restricted to the high-confidence valid subset.

## Execution contracts

| Contract | Result |
|---|---:|
| Temporal horizon | 16 actions |
| Action-equivalence max / mean abs error | 0.00000000 / 0.00000000 |
| Snapshot state / RGB restore max error | 0.00000000 / 0 |
| Open-loop repeat state / RGB max error | 0.00000000 / 0 |
| Demo profile vs independent replay max translation error (m) | 0.0008364592 |
| Paired start pose / current RGB max error | 0.0000000000 / 0 |

## Coverage

Phase distribution: `{'active_manipulation': 80, 'contact_onset': 80, 'no_effect_approach': 80, 'placement_late_effect': 80}`.

2D valid: 561/640 (87.7%); V1 3D teacher valid: 104/640 (16.2%); 3D high-confidence valid: 84/640 (13.1%).

## Mean consequence errors

Lower is better. 2D values are normalized view-space errors; 3D values are metres on the high-confidence subset.

| Model | E_visual 2D | E_action 2D | E_closure 2D | E_visual 3D | E_action 3D | E_closure 3D |
|---|---:|---:|---:|---:|---:|---:|
| imagewam | 0.10206 | 0.03718 | 0.09729 | 0.12515 | 0.00749 | 0.12585 |
| geoeffect | 0.09717 | 0.03636 | 0.09446 | 0.12386 | 0.01005 | 0.12398 |

## Paired GeoEffect minus ImageWAM deltas

- `e_visual_2d`: n=275, mean=-0.00701, median=-0.00018, GeoEffect lower in 140 pairs.
- `e_action_2d`: n=317, mean=-0.00081, median=0.00000, GeoEffect lower in 158 pairs.
- `e_closure_2d`: n=275, mean=-0.00478, median=0.00000, GeoEffect lower in 136 pairs.
- `e_visual_3d_l2_m`: n=37, mean=-0.00224, median=-0.00246, GeoEffect lower in 23 pairs.
- `e_action_3d_l2_m`: n=37, mean=-0.00066, median=0.00000, GeoEffect lower in 12 pairs.
- `e_closure_3d_l2_m`: n=37, mean=-0.00239, median=-0.00162, GeoEffect lower in 21 pairs.

## Four-quadrant counts

- ImageWAM: `{'Q4_visual_bad_action_bad': 32, 'Q1_visual_good_action_good': 35, 'Q3_visual_bad_action_good': 7, 'Q2_visual_good_action_bad': 8}`
- GeoEffect: `{'Q4_visual_bad_action_bad': 33, 'Q1_visual_good_action_good': 27, 'Q2_visual_good_action_bad': 10, 'Q3_visual_bad_action_good': 7}`

## Formal offline analysis

Task-cluster bootstrap analysis is complete. GeoEffect significantly improves
2D visual-to-demo effect grounding (`delta=-0.00701`, 95% CI
`[-0.01342,-0.00216]`), while action consequence is unchanged and 2D
visual-action closure shows a non-significant improvement trend
(`delta=-0.00478`, 95% CI `[-0.01009,+0.00021]`). Extreme mismatch counts do
not decrease. The resulting evidence level is:

```text
PARTIAL_MISALIGNMENT_EVIDENCE
```

See `docs/future_action_consequence_misalignment_audit.md` and
`formal_analysis/formal_statistics.json` for the complete analysis.

## Completion gate

TEMPORAL_HORIZON_VERIFIED

ACTION_EQUIVALENCE_VERIFIED

SNAPSHOT_RESTORE_VERIFIED

EFFECT_COORDINATES_VERIFIED

FULL_320_COMPLETE
