# GeoEffect resource execution plan — 2026-08-24

## Scheduling principle

The retained eight-GPU worker owns the critical path: work whose result decides
the next experiment, depends on the immediately preceding artifact, or benefits
from automatic failure diagnosis. Independent work goes to separate scheduler
submissions so it does not lengthen the critical path.

## Retained-worker critical path

1. Preserve the current RoboTwin ImageWAM `step_005000` weights and resumable
   state, then stop that child job. Do not spend more retained-worker time on a
   single unmatched RoboTwin arm.
2. Train paper-matched LIBERO GeoEffect from the same raw FLUX.2 and LIBERO
   Action-DiT initialization as released ImageWAM: eight GPUs, batch 10/GPU,
   global batch 80, ten epochs / 34,720 optimizer steps.
3. Evaluate the GeoEffect checkpoint on all 40 standard LIBERO tasks and
   absolute trials 0--24 (1,000 episodes), using the plain ImageWAM inference
   graph. Compare against the separately evaluated released ImageWAM baseline
   with exact initial-state fingerprints.
4. Stop and inspect the paired result before automatically spending another
   day on seeds or ablations. A positive result advances to confirmation; a
   null/negative result advances to loss/teacher diagnosis.

Queue order:

- current: RoboTwin ImageWAM checkpoint gate at step 5,000;
- pending: `20260824T083512904666Z__libero-geoeffect-paper-matched-e10-lw0p02-r1__4dcb`;
- pending: `20260824T085112054814Z__libero-geoeffect-paper-full40-method-eval__f39e`.

## Baseline reuse gate

Do not rerun ImageWAM before the primary GeoEffect result. The earlier
paper-matched ImageWAM reproduction already completed all 40 tasks × 25 trials:
`974/1000 = 97.4%` overall. Use it as the screening reference.

That historical run predates episode fingerprint logging, and its local
checkpoint has since been removed. Therefore it cannot support exact paired
McNemar/win-loss analysis. Only if GeoEffect is competitive enough for a final
claim should the released checkpoint be rerun with the new exact-paired
evaluator. The prepared command remains available but is not scheduled now:

```bash
cd /data/user/mask3dimagewam/maskimagewam && bash scripts/flux2/submit_libero_imagewam_release_full40_baseline_8gpu.sh
```

## Separate training submissions

These arms are independent of the retained-worker checkpoint and can train in
parallel. Both use the published 10-epoch / global-batch-80 recipe and the same
raw initialization as the primary arm.

1. **2D-only GeoEffect, paper-matched from-init**: the highest-priority
   attribution arm for whether 3D adds value beyond target-conditioned 2D
   displacement. It loads masks but deliberately does not load the 14 GB 3D
   geometry sidecar.

   ```bash
   cd /data/user/mask3dimagewam/maskimagewam && bash scripts/flux2/submit_libero_geoeffect_2d_paper_matched_8gpu.sh
   ```

2. **Teacher-free DirectAlign, paper-matched from-init**: the mechanism control
   for whether two extra heads aligning only to each other can help without the
   physical effect teacher. It loads neither mask nor geometry sidecars.

   ```bash
   cd /data/user/mask3dimagewam/maskimagewam && bash scripts/flux2/submit_libero_geoeffect_direct_paper_matched_8gpu.sh
   ```

If only one extra allocation is available, run 2D-only first. If two are
available, submit both; their label-side I/O has been separated to avoid
unnecessary geometry reads.

## Parallel work after the primary checkpoint exists

1. **LIBERO-Pro robustness**: evaluate released ImageWAM and the selected
   GeoEffect checkpoint in parallel with confirmation training. It depends on
   the primary GeoEffect checkpoint but not on later ablations.
2. **Image-edit quality diagnostics**: validation reconstruction/edit metrics
   and a small visual panel. This can use one or two GPUs and must not occupy
   the retained eight-GPU critical path.
3. **Confirmation seed or no-agreement ablation**: choose only after reading the
   primary, 2D-only and DirectAlign results; do not spend a full run on both
   before the mechanism is known to work.

## Conditional work, not scheduled yet

- If the full-40 paired delta is positive, run one confirmation seed and the
  2D-only arm; then start LIBERO-Pro.
- If the delta is near zero, first inspect per-suite effects, teacher coverage,
  effect-head RMS and edit/action alignment. Do not blindly launch more seeds.
- If the delta is negative, retain the checkpoint and diagnostics but return to
  the teacher/loss interface before any long ablation.
- RoboTwin from-init, GeoBind collection, SelfWAM-style, and Mask-ImageWAM are
  off the current critical path. Existing results remain useful context, but
  they should not delay the paper-matched LIBERO test.

## Initial duration estimates

- RoboTwin step 5,000 gate: roughly 2--3 hours from step 4,810.
- Paper-matched GeoEffect training: provisionally 24--36 hours; replace this
  estimate with measured step-100/500 throughput.
- Paper-matched 2D-only or DirectAlign training: each provisionally 24--36
  hours on eight GPUs.
- GeoEffect full-40, 25-trial evaluation: provisionally 8--16 hours on eight GPUs.
- Exact-paired baseline rerun: zero time now; 8--16 hours only if the method
  result justifies a final paired claim.
- Pair analysis: minutes after both arms are complete.

These are planning ranges, not claimed runtimes; launcher heartbeats and the
first 100 steps/episodes determine the revised ETA.
