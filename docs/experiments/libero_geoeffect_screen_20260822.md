# LIBERO mask-free GeoEffect screen

Date: 2026-08-22

## Question

Test whether a training-only geometric-effect objective improves an already
trained ImageWAM policy on LIBERO, and separately identify whether any gain
comes from the effect objective itself or from its reliable 3D component.

This experiment does **not** train a mask predictor and does **not** expose a
mask, camera calibration, 3D reference, or GeoEffect head to the deployed
policy. Target masks and calibrated `K/T` are read only by the loss-side teacher
during training. All three closed-loop arms use the same plain ImageWAM
inference configuration.

## Teacher quality contract

The label is a relative endpoint effect:

- per view: `Δu, Δv, Δlog(area)`;
- when reliable: world-frame `Δx, Δy, Δz`.

The 3D teacher independently estimates current and endpoint target centroids
with a calibrated two-view visual hull. A projection-cycle check then projects
both centroids back into their corresponding cameras and compares the implied
image-plane displacement with the observed mask-centroid displacement. The
cycle confidence continuously downweights 3D rows; rows with fewer than two
supporting views or confidence below `0.10` are rejected. Rejecting 3D never
removes a valid 2D label.

The task-balanced 4,096-window audit passed:

- 2D pair-valid fraction: `0.7922`;
- 3D pair-valid fraction after the gate: `0.2244`;
- mean confidence of valid 3D rows: `0.6352`;
- non-trivial 2D row fraction: `0.7581`;
- non-trivial fraction among valid 3D rows: `0.9695`;
- 3D displacement norm p50/p90/p99: `0.106/0.204/0.404 m`.

This guarantees that training is stopped when the teacher violates registered
coverage, confidence, non-triviality, or magnitude checks. It does not claim
that an analytic teacher is ground truth or guarantee a policy improvement;
closed-loop evaluation remains the deciding evidence.

## Matched training arms

All arms use the same 30k ImageWAM checkpoint, dataset statistics, four LIBERO
suites, seed 42, global batch 48, optimizer settings, and 2,500 continuation
steps. Only the registered auxiliary objective differs:

1. `ImageWAM`: no GeoEffect objective;
2. `GeoEffect-2D`: fixed-width effect heads, only 2D teacher entries active;
3. `GeoEffect-2D+3D`: identical head width plus cycle-gated 3D entries.

The third arm passed a real-data one-batch forward/backward check. It emitted no
`loss_mask`; GeoEffect, video/edit, and action branches all had finite non-zero
gradients. Peak memory was `17.64 GiB` for the diagnostic batch.

## Closed-loop screen

The first gate uses 13 historically non-perfect LIBERO tasks and disjoint
absolute trials 25--49: `13 × 25 = 325` paired episodes per arm. This is an
enriched mechanism screen, not the final benchmark. Initial-state fingerprints,
evaluation seeds, tasks, and trial IDs must match across all three arms.

The reported paired contrasts are:

- `GeoEffect-2D − ImageWAM`: does effect binding help at all?
- `GeoEffect-2D+3D − GeoEffect-2D`: is there an incremental 3D contribution?
- `GeoEffect-2D+3D − ImageWAM`: does the complete method improve the policy?

If the complete arm improves but the 3D incremental contrast does not, the
result supports effect binding but not a 3D claim. A positive screen is followed
by all 40 tasks, more training seeds, and a formal task-unbiased evaluation. A
negative screen stops scale-up and uses the paired transitions to diagnose
whether the 2D objective or the sparse 3D rows caused the regression.

## Execution

The end-to-end eight-GPU launcher performs teacher audit, real-batch backward,
three sequential training arms, three sequential held-out evaluations, and the
paired report in one scheduler submission:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_libero_geoeffect_screen_train_eval_8gpu.sh
```

The task is intentionally not launched on the development GPU because it is
well above the 30-minute single-GPU threshold.
