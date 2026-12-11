# SAM3 Mask V2 Failure Analysis

## Frozen V1 Evidence

- Store: `libero_sam3_masks_final_8gpu/merged`
- Mask version: `f152db115915c524f22cb76e7c4e178f008f317bf855d2fcf9bd1f31ef723785`
- Prompt map: `8a40937ae69e17bcc354a74f62f3656a2ae662d34e099ace53ec616a744d085a`
- Processed frame-camera pairs: 555,426 / 555,426
- Endpoint-pair validity: 97.63%
- Human-reviewed decisions: 71 pass, 50 fail, 0 unsure
- Valid-mask random review: 37 pass, 3 fail

The immutable export, SQLite snapshot, canonical audit, prompt map, and checksums
are in `var/mask_audit/exports/v1_frozen_20260716`.

## Failure Distribution

| Error | Count |
| --- | ---: |
| false negative | 39 |
| wrong object | 10 |
| prompt ambiguity | 8 |
| expected occlusion (co-labeled evidence) | 6 |

The dominant failing prompt groups are `milk carton` (16), `black knob` (9),
`black bowl` (9), `can; blue box` (3), and `blue box` (3). Failures occur in
both external and wrist cameras, so wrist occlusion alone does not explain them.

## Root Causes

### Generic visual vocabulary

`can`, `bottle`, `box`, `bowl`, and `black knob` do not identify the intended
LIBERO object reliably. V2 must use visually grounded noun phrases such as
`red and white milk carton`, `alphabet soup can`, `blue cream cheese box`, and
`round black stove control knob`. Candidate wording must be verified on real
frames rather than accepted from task text alone.

### Area-only instance selection

Wrist prompts commonly use `max_area`. In close views this selects the basket,
plate, drawer, or another large region instead of the manipulated object. Motion
alone is also insufficient because the wrist camera moves. V2 must rank tracks
with prompt confidence, temporal coverage, continuity, plausible area, and
camera-aware geometry rather than one area statistic.

### Prompt masks are unioned before validity gating

V1 calculates per-prompt validity but unions every raw prompt mask. It then uses
the maximum prompt confidence and total union area for final validity. A bad mask
from one prompt can therefore survive when another prompt supplies a passing
confidence. V2 must gate each target mask before target-level union, and final
confidence must only include masks that entered the union.

### Multi-target provenance is lost

Tasks such as `can; tomato sauce bottle` store only one binary union. The final
store cannot show which semantic target produced a basket-sized error. V2 must
retain target and alias selection statistics even when the training sidecar
remains a binary union.

### Single seed frame

Every prompt is currently added on frame zero and propagated forward. A target
that is absent, tiny, or occluded at frame zero can fail for the entire episode.
V2 should use an adaptive keyframe only if the local official SAM3 API supports
correct propagation from that frame; this must be verified before implementation.

## V2 Regression Set

The 50 reviewed failures are mandatory regression evidence. Pilot evaluation
must also include at least eight V1 pass controls and every multi-target task.
The agent must render and inspect V1/V2 comparisons itself. Numeric `valid=True`
is not semantic evidence.

## Acceptance Gate

- No basket, plate, or drawer mask for a small-object-only target.
- Severe wrong-object count is zero in the reviewed pilot set.
- Milk-carton and stove-knob false negatives are materially reduced.
- No regression on V1 pass controls.
- Missing prompt statistics remain zero.
- Endpoint-pair validity does not regress below the V1 reference without a
  documented, visually verified reason.
