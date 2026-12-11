# GeoEffect V3 staged-training diagnosis (2026-08-30)

## Executive conclusion

The conservative staged run is **numerically healthy but scientifically inconclusive**.
It does not show optimizer instability, loss spikes, NaN/Inf, effect-head collapse, or a
broken resume. Its standard-LIBERO score is 97.2%, versus 98.0% for the independently
trained paper-matched ImageWAM and 98.2% for from-start GeoEffect V1. The paired
differences are not statistically significant.

The main identifiable weakness is that the current schedule is too conservative:

- 0--20% of training has no GeoEffect supervision;
- 20--40% linearly ramps from zero to the target weight;
- only 40--100% uses the full target weight.

This is only 70% of the full-strength GeoEffect exposure of a from-start run. The effect
heads are also left untrained until step 6,944. They learn after the transition, but remain
less well grounded than the V1 heads at the end of the same total training budget.

Because the GeoEffect ramp overlaps the global cosine decay, the discrepancy is larger in
optimizer-update terms: summing `learning_rate * GeoEffect_loss_weight` over logged steps
gives only 48.6% of the from-start V1 value. The absolute learning rate is configured
correctly; it is the interaction between the delayed objective and the non-reset global
scheduler that makes the auxiliary update budget especially small.

This run isolates **staging only**. It still uses the V1 teacher and full gradient routing;
it does not test Fast V3 teacher quality or semantic-preserving routing.

## Experiment contract

Run:

`libero-geoeffect-v3-staged-v1teacher-e10-lw0p02-seed42-r1`

Schedule:

- Stage I, steps 0--6,944: ImageWAM only, GeoEffect multiplier 0;
- Stage II, steps 6,944--13,888: linear multiplier 0 to 1;
- Stage III, steps 13,888--34,720: multiplier 1.

The staged run and from-start V1 use the same data suites, global batch 80, 10 epochs,
34,720-step horizon, learning-rate schedule, seed, augmentation protocol, V1 teacher,
loss weight 0.02, and mask-free inference graph. Stage I was saved as a complete
resumable checkpoint and the continuation reached step 34,720 correctly.

## Training behavior

### Stage I: the bootstrap works as intended

| Run | Total loss | Action loss | Image-edit loss | Mean grad norm |
|---|---:|---:|---:|---:|
| ImageWAM | 0.22174 | 0.10291 | 0.11883 | 1.4898 |
| Staged V3 | 0.22181 | 0.10297 | 0.11884 | 1.4711 |
| From-start V1 | 0.22494 | 0.10261 | 0.11926 | 1.4779 |

The staged prefix is effectively an ImageWAM trajectory. Therefore, the implementation
does prevent early GeoEffect contamination.

### Stage II: stable transition, cold effect heads

| Run | Total | Action | Image edit | Weighted Geo | Raw Geo | Edit-to-teacher | Action-to-teacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| From-start V1 | 0.15697 | 0.05529 | 0.09940 | 0.00228 | 0.11407 | 0.04573 | 0.05369 |
| Staged V3 | 0.15566 | 0.05516 | 0.09915 | 0.00135 | 0.14796 | 0.06776 | 0.06407 |

There is no transition spike. The first active GeoEffect record has a raw loss around
0.204, then decreases normally. However, the newly activated heads start substantially
behind the already trained V1 heads.

### Stage III: main objectives recover, auxiliary grounding remains behind

| Run | Total | Action | Image edit | Weighted Geo | Raw Geo | Edit-to-teacher | Action-to-teacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| From-start V1 | 0.11738 | 0.02913 | 0.08628 | 0.00197 | 0.09832 | 0.03518 | 0.04894 |
| Staged V3 | 0.11711 | 0.02895 | 0.08603 | 0.00212 | 0.10621 | 0.04017 | 0.05172 |

The policy's main training objectives are not damaged. Yet staged V3 has about 8% higher
raw GeoEffect error over Stage III.

### Final 1,000 steps

| Run | Total | Action | Image edit | Raw Geo | Edit-to-teacher | Action-to-teacher | Shuffled-action gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| ImageWAM | 0.09792 | 0.01736 | 0.08058 | -- | -- | -- | -- |
| From-start V1 | 0.10079 | 0.01791 | 0.08108 | 0.08966 | 0.02985 | 0.04613 | 0.09015 |
| Staged V3 | 0.10045 | 0.01800 | 0.08045 | 0.09904 | 0.03446 | 0.05025 | 0.08968 |

Relative to from-start V1, staged V3 ends with approximately:

- 10.5% higher raw GeoEffect error;
- 15.4% higher edit-to-teacher error;
- 8.9% higher action-to-teacher error.

The shuffled-action gap is nearly identical and both effect-head magnitudes remain
non-zero. Thus the mechanism has not collapsed; it is simply less converged.

## Teacher bottleneck remains unchanged

During the GeoEffect-active portion of staged training:

- 2D pair validity: 67.43%;
- 3D pair validity: 18.19%;
- overall validity: 38.26%;
- mean valid-3D confidence: 0.532;
- effective 2D teacher mass: 12.921;
- effective 3D teacher mass: 1.358.

Only about 9.5% of the effective teacher mass is 3D. These values match from-start V1
within sampling variation. Staging changes when gradients enter; it cannot repair sparse
or uncertain 3D supervision, and it does not prevent the dense 2D target from dominating.

## Closed-loop standard LIBERO result

### Staged V3 versus paper-matched ImageWAM

| Scope | Episodes | Staged V3 | ImageWAM | Delta |
|---|---:|---:|---:|---:|
| Overall | 1,000 | 97.20% | 98.00% | -0.80 pp |
| LIBERO-10 | 250 | 94.40% | 96.00% | -1.60 pp |
| Goal | 250 | 97.20% | 98.40% | -1.20 pp |
| Object | 250 | 100.00% | 99.60% | +0.40 pp |
| Spatial | 250 | 97.20% | 98.00% | -0.80 pp |

Paired counts are 16 staged-only successes and 24 ImageWAM-only successes. Exact
McNemar p=0.2682 and task-bootstrap 95% CI is [-1.8, +0.1] pp. This is not a statistically
resolved degradation.

### Staged V3 versus from-start V1

Staged V3 is 97.20% versus 98.20% for V1, a -1.0 pp paired difference. Exact McNemar
p=0.1325 and task-bootstrap 95% CI is [-2.3, +0.2] pp. Again, the data do not establish a
real difference, but there is no positive standard-LIBERO signal for staging.

The largest staged-versus-ImageWAM drops occur in multi-object/multi-stage tasks and the
stove-switch task, while the simple Object suite reaches 100%. This pattern is compatible
with an endpoint-displacement objective helping simple object effects more than staged or
articulated behaviors, but each task has only 25 trials and the observation is a hypothesis,
not a causal finding.

## Why the result is not better

1. **The schedule removes supervision rather than merely delaying backbone coupling.**
   Integrated over training, the normalized GeoEffect weight is
   `0.2*0 + 0.2*0.5 + 0.6*1 = 0.70`. After accounting for the cosine learning-rate
   schedule, the integrated `LR * loss_weight` is only 48.6% of V1. This directly explains
   the higher final teacher errors.

2. **The effect heads cold-start at step 6,944.** The schedule protects the shared
   representation, but also leaves the small heads completely uncalibrated. Part of the
   remaining budget is spent catching up rather than shaping policy-relevant features.

3. **Staging does not address the teacher bottleneck.** The same sparse V1 3D anchors and
   2D-dominated effective mass remain. The current run therefore cannot test whether more
   reliable physical anchors improve robustness.

4. **Full gradient routing is still used after the transition.** Delaying full-backbone
   gradients does not guarantee semantic preservation; it only moves the same coupling to
   a later time. Any language/object degradation must be checked on LIBERO-Plus.

5. **GeoEffect is training-only.** At inference, the effect heads are absent. Better
   auxiliary prediction matters only insofar as its gradients improve shared policy
   representations. A weak late auxiliary signal can be strong enough to perturb those
   representations but too weak to build a better physical abstraction.

6. **Standard LIBERO is at ceiling.** With ImageWAM near 98%, only about 20 baseline
   failures remain. A net change of eight episodes is both behaviorally small and within
   the present statistical uncertainty. LIBERO-Plus is the decisive evaluation for the
   intended robustness claim.

7. **The exact shared-prefix control arm has not yet been trained.** The current ImageWAM
   comparator is paper-matched and independently trained, not a pure continuation from the
   identical step-6,944 optimizer/RNG state. It is a valid benchmark comparator but cannot
   isolate staging as cleanly as the planned Branch-A continuation.

## Recommended interpretation and next decision

Do not label this run a failure. The correct current statement is:

> Staging successfully avoids early objective interference and remains stable, but the
> 20% off + 20% ramp schedule undertrains GeoEffect and gives no standard-LIBERO gain.

The running LIBERO-Plus evaluation must decide whether the weaker late coupling preserves
language robustness while retaining camera/hard-setting benefits. After that result:

1. run the exact ImageWAM continuation from the same shared-prefix state for causal
   attribution;
2. if staging is useful but underpowered, train effect heads during Stage I with the
   backbone detached, then ramp only the GeoEffect gradient entering the shared backbone;
3. alternatively shorten the off/ramp period (for example 10% + 10%) rather than simply
   raising the final loss weight;
4. test semantic-preserving gradient routing separately;
5. test Fast V3 teacher only after the training formulation is selected, so teacher and
   schedule effects remain attributable.

At the time of this report, staged V3 LIBERO-Plus evaluation is still running and has no
valid final score. No follow-up training decision should be made from its partial rollouts.
