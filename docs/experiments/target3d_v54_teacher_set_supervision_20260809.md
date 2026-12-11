# Target3D V5.4 multi-point teacher supervision repair (2026-08-09)

## Confirmed conflict

V5.4 sets `attention_token_offset_scale: 0`, so all sparse tokens share the
same predicted 2D attention center and the same raw triangulated reference.
The opt-in visual-hull teacher, however, returns an unordered set of distinct
3D points.  Four old paths treated that set as an index-aligned token list:

- `teacher_reference` compared raw shared references to distinct points by
  index;
- `teacher_projection_correspondence` compared one shared 2D center to every
  distinct projected point by index;
- teacher forcing copied distinct teacher points directly into the coarse
  triangulated reference;
- semantic-reliability targets and diagnostics used the same arbitrary index
  correspondence.

These objectives cannot be satisfied simultaneously.  The observed large
teacher error and collapsed final references were therefore not evidence that
multi-point deformable geometry was intrinsically ineffective.

## Repaired mathematical contract

The coarse and final roles are now separated:

1. The raw attention/ray branch predicts a shared object centroid.  Its 3D
   teacher is the finite masked centroid of the visual-hull set.
2. Shared 2D attention is supervised only by the per-view projected teacher
   centroid (center Smooth-L1 plus the existing centroid heatmap).
3. Teacher forcing blends the coarse reference with the repeated teacher
   centroid.  It no longer injects the final point set into token slots.
4. Final `current_reference` values are matched against the unordered teacher
   set with symmetric masked Chamfer plus deterministic balanced matching.
   Predicted-to-teacher proximity and teacher-to-predicted coverage are both
   required.  The balanced branch canonicalizes detached teacher points by a
   stable XYZ lexicographic sort and pairs them with fixed token identities;
   this removes Chamfer's zero-gradient stationary point at a perfectly
   symmetric collapsed centroid.  Only references marked by
   `current_reference_geometry_valid` participate.
5. Semantic reliability uses the same permutation-invariant two-direction set
   quality, additionally weighted by final mask support.
6. Multi-point diagnostics report centroid error, final-set Chamfer distance,
   teacher-set radius, and the fraction geometrically reachable from the
   initial references under the configured trust radius.

The V5.4 LIBERO and RoboTwin recipes weight the new
`teacher_reference_set_matching` term by `0.01`.  The trainer already consumes
all returned TargetGeometry losses through `loss_weights`, so no custom
training loop path is required.

The matching implementation remains on the training device: it uses stable
`torch.argsort` and `gather`, with no CPU synchronization, SciPy dependency, or
inference-time computation.  Cardinality mismatch is handled by pairing only
the common valid ranks while Chamfer covers unmatched members.

## Deliberate non-changes

- `attention_token_offset_scale` remains zero.  Learned token embeddings and
  deformable heads, not arbitrary fixed 2D offsets, own final set expansion.
- `token_repulsion` remains disabled in V5.4.  Symmetric Chamfer provides an
  object-aware coverage signal; a generic world-scale repulsion can over-expand
  small objects.
- Legacy repeated-point visual-hull teachers retain their original indexed
  loss, projection, forcing, semantic, and metric branches.  The new branch is
  selected only by the training-only
  `teacher_reference_set_matching_enabled` auxiliary marker.
- The native FutureTarget3D stream is separate: its target builder already
  replaces raw teacher ordering with the teacher centroid plus bounded current
  offsets when `preserve_current_offset_max > 0`, and V5.4 does not route that
  stream at runtime.  It was not rewritten as part of this current-reference
  bug fix.

## Trust-radius calibration

The inherited proof recipe used a `0.015 m` total refinement ceiling.  In the
random-data calibration, teacher-set radius/coarse-centroid error was commonly
`3--4 cm`, leaving only `3--8%` of teacher points reachable in early windows.
V5.4 now uses a `0.05 m` ceiling in both LIBERO and RoboTwin.  This is a hard
maximum, not a requested object radius: tail reachability increased to about
`54%`, while actual offsets stayed around `1.7 mm` and trust/cap saturation
remained zero.  The value is also part of the checkpoint behavior contract so
evaluation cannot silently load the same weights under another metric bound.

The fixed-batch weight control kept `teacher_reference_set_matching=0.01`.
Increasing it to `0.05` changed final Chamfer only from `1.77 cm` to `1.72 cm`
and weakened token spread/action advantage, so a larger weight is not adopted.

## Verification

- TargetGeometry + V5.4 config/pipeline tests: 57 passed.
- ImageWAM integration + V5/V5.1 config/checkpoint tests: 64 passed.
- Combined final targeted run after all edits: 121 passed.
- Whole-project final regression after integration: 398 passed, 4 subtests
  passed.
- Tests explicitly cover centroid satisfiability, teacher permutation
  invariance (including identical prediction gradients), nonzero finite
  per-token gradients from an exactly collapsed symmetric centroid, invalid
  and unequal-cardinality sets, centroid-only projection, centroid teacher
  forcing, set-invariant semantic reliability, legacy repeated teachers, and
  exclusion of visible workspace fallbacks from 3D spread diagnostics.
