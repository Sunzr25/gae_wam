# Future–Action Consequence Misalignment Audit

Date: 2026-09-02  
Status: full phase-balanced offline analysis complete

## Executive conclusion

```text
PARTIAL_MISALIGNMENT_EVIDENCE
OFFLINE_MISALIGNMENT_AUDIT_COMPLETE
```

The data support the claim that future-image quality and executed-action
quality are related but not equivalent. Within a task, their rank correlation
is only moderate, and both `Visual Good / Action Bad` and
`Visual Bad / Action Good` states occur in the preregistered sample.

GeoEffect provides clear evidence of better **visual effect grounding**:
the object effect implied by its predicted endpoint is closer to the
demonstration effect than ImageWAM's. It does **not** yet provide strong
evidence that all visual–action consequence mismatch is reduced. The primary
2D closure metric improves in the mean, but its task-cluster interval narrowly
includes zero, its median change is zero, and extreme quadrant mismatch does
not decrease.

The strongest defensible mechanism statement is therefore:

> ImageWAM's predicted visual endpoint and its executed action consequence are
> only partially coupled. GeoEffect improves grounding of the edited target
> effect while approximately preserving action consequence quality, but this
> audit does not establish a universal reduction in future–action mismatch.

No model was trained and no additional replay was launched for this analysis.

## 1. Protocol and contracts

The frozen primary sample contains 320 identities from all 40 Standard LIBERO
tasks. Every task contributes two states from each of four demonstration-only
phases:

- no-effect / approach;
- contact onset;
- active manipulation;
- placement / late effect.

Each identity is evaluated from the same simulator snapshot by paper-matched
ImageWAM and GeoEffect V1, yielding 640 arm-runs. State selection used only
demonstration displacement, contact, velocity, and effect magnitude; it did
not use either model's output or success.

| Contract | Result |
|---|---:|
| Temporal horizon | 16 actions |
| Action-equivalence max / mean absolute error | 0 / 0 |
| Snapshot state / RGB restore max error | 0 / 0 |
| Open-loop repeat state / RGB max error | 0 / 0 |
| Paired start pose / current RGB max error | 0 / 0 |
| Demo profile vs independent replay max translation error | 0.836 mm |

The diagnostic future-image path does not feed back into action inference.
Both arms retain the normal ImageWAM inference graph; GeoEffect uses no mask,
3D module, or effect head at inference.

## 2. Available artifacts

| Artifact | Available | Use in this audit |
|---|---:|---|
| Current RGB | Yes | Model input and effect origin |
| Predicted endpoint RGB | Yes | Visual-implied future |
| Executed endpoint RGB | Yes | Result after fixed 16-action open-loop chunk |
| Demonstration endpoint RGB | Yes | Demonstration reference |
| Predicted action chunk | Yes | Exact 16-action diagnostic output |
| Current/executed/demo oracle masks | Yes | Evaluation only |
| Predicted endpoint SAM3 mask | Yes | Evaluation only |
| Before/after simulator object pose | Yes | Executed 3D consequence |
| Exact task/phase/state identity | Yes | Pairing and task clustering |
| Matched closed-loop success label | No | Success ROC/PR analysis is unavailable |

Primary replay root:

```text
artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3
```

## 3. Metrics and statistical unit

For each diagnostic state:

```text
e_visual = effect(current, predicted endpoint)
e_exec   = effect(current, executed endpoint / simulator pose)
e_demo   = effect(current, demonstration endpoint / simulator pose)

E_visual  = D(e_visual, e_demo)
E_action  = D(e_exec, e_demo)
E_closure = D(e_visual, e_exec)
```

The all-sample primary space is the confidence-weighted 2D effect
`[du, dv, dlogA]` over valid views. 3D `[dx,dy,dz]` is reported only when both
models pass the V1 high-confidence gate.

All model comparisons are paired by identity. Confidence intervals use 10,000
task-cluster bootstrap replicates over 40 tasks. The accompanying sign-flip
test uses task-level mean deltas. Lower error is better.

Pixel target-region MAE uses the model-independent union of current and
demonstration oracle target masks. Masks are never policy inputs.

## 4. Primary paired results

### 4.1 2D consequence metrics

| Metric | Paired N | ImageWAM | GeoEffect | GeoEffect − ImageWAM | Task-bootstrap 95% CI | Task sign-flip p |
|---|---:|---:|---:|---:|---:|---:|
| `E_visual 2D` | 275 | 0.10151 | 0.09451 | **−0.00701** | **[−0.01342, −0.00216]** | **0.0064** |
| `E_action 2D` | 317 | 0.03718 | 0.03636 | −0.00081 | [−0.00293, +0.00127] | 0.4732 |
| `E_closure 2D` | 275 | 0.09654 | 0.09176 | −0.00478 | [−0.01009, +0.00021] | 0.1981 |

Interpretation:

1. GeoEffect significantly improves what the **predicted endpoint says the
   object will do** (`E_visual`).
2. The physical effect caused by the predicted action is approximately
   unchanged (`E_action`).
3. Visual–action closure improves by about 0.0048 on average, but this is a
   trend rather than a statistically secure task-level result.

The visual improvement is heterogeneous. For `E_visual`, 140/275 pairs favor
GeoEffect, 132 favor ImageWAM, and 3 tie; the paired median is only −0.00018.
For `E_closure`, wins are exactly 136 versus 136 with 3 ties. GeoEffect removes
some large ImageWAM visual failures rather than uniformly shifting every state.

### 4.2 High-confidence 3D subset

| Metric | Paired N | ImageWAM | GeoEffect | Delta | 95% CI |
|---|---:|---:|---:|---:|---:|
| `E_visual 3D` | 37 | 123.54 mm | 121.30 mm | −2.24 mm | [−13.12, +9.16] mm |
| `E_action 3D` | 37 | 7.73 mm | 7.08 mm | −0.66 mm | [−1.54, +0.20] mm |
| `E_closure 3D` | 37 | 124.39 mm | 122.00 mm | −2.39 mm | [−14.03, +9.21] mm |

The 3D intersection is too small and too noisy for a model-comparison claim.
This is analyzed further in Section 9.

## 5. Visual quality is not equivalent to action quality

Within-task percentile normalization removes the easiest task-difficulty
confound. The table reports Pearson correlation between task-local ranks.

| Visual diagnostic vs `E_action 2D` | ImageWAM r [95% CI] | GeoEffect r [95% CI] |
|---|---:|---:|
| Effect-space `E_visual 2D` | 0.387 [0.270, 0.500] | 0.314 [0.186, 0.438] |
| Full-frame predicted-vs-demo MAE | 0.241 [0.127, 0.352] | 0.184 [0.075, 0.294] |
| Target-region predicted-vs-demo MAE | **0.455 [0.332, 0.571]** | **0.366 [0.228, 0.497]** |
| Background predicted-vs-demo MAE | 0.147 [0.018, 0.268] | 0.095 [−0.036, 0.226] |

Three conclusions follow:

- Better predicted futures tend to accompany better action consequences, so
  the two branches are not independent.
- Correlations are far below one, leaving substantial state-level decoupling.
- Target-object fidelity is much more informative than full-frame or
  background fidelity. This directly supports object-centric consequence
  supervision rather than treating all image pixels as equally relevant.

`E_closure` itself correlates with `E_action` at only 0.269 for ImageWAM and
0.256 for GeoEffect. In this audit, closure is therefore not proven to be a
better action-quality predictor than target-region fidelity.

## 6. Four-quadrant mismatch analysis

Thresholds are computed separately inside each task and arm, as preregistered:
bottom quartile is Good and top quartile is Bad.

| Arm | Q1 good/good | Q2 visual-good/action-bad | Q3 visual-bad/action-good | Q4 bad/bad | Q2+Q3 / all four corners |
|---|---:|---:|---:|---:|---:|
| ImageWAM | 35 | 8 | 7 | 32 | 15/82 = 18.3% [9.5%, 28.0%] |
| GeoEffect | 27 | 10 | 7 | 33 | 17/77 = 22.1% [11.8%, 33.8%] |

For ImageWAM:

- `P(Action Bad | Visual Good) = 11.4%`;
- `P(Action Good | Visual Bad) = 10.0%`.

These nonzero Q2/Q3 populations are direct evidence that visual and control
quality are not interchangeable. However, GeoEffect's arm-local mismatch-rate
change is +3.8 pp with a wide task-bootstrap interval
`[−4.7,+12.2] pp`; mismatch is not reduced.

As a sensitivity check, applying ImageWAM's fixed task thresholds to both
models gives a larger GeoEffect mismatch rate, driven mostly by more
`Visual Bad / Action Good` states. This reinforces that GeoEffect's average
visual gain is heterogeneous; it should not be presented as universal closure.

## 7. Image fidelity

Against the demonstration endpoint, generation quality is broadly preserved:

| Pixel MAE region | ImageWAM | GeoEffect | Delta [95% CI] |
|---|---:|---:|---:|
| Full frame | 11.581 | 11.650 | +0.069 [−0.117, +0.262] |
| Target region | 28.697 | 28.459 | −0.238 [−0.915, +0.412] |
| Background | 9.986 | 10.118 | +0.132 [−0.048, +0.334] |

Against each model's own executed endpoint:

- target-region MAE is unchanged within uncertainty (`−0.129`, CI
  `[−1.399,+1.034]`);
- full-frame MAE is worse by `+0.349` (CI `[+0.106,+0.602]`);
- the worsening comes from background MAE (`+0.405`, CI
  `[+0.165,+0.660]`).

The latter should not be called worse object consequence prediction. Different
actions also change robot/background pixels, while the target-region result is
unchanged. It instead shows why pixel fidelity and task-relevant consequence
must be reported separately.

LPIPS was not computed because the project environment has no existing LPIPS
implementation or weights; no dependency was downloaded for this audit.

## 8. Where the mean closure trend comes from

| Demonstration phase | Paired N | GeoEffect − ImageWAM `E_closure 2D` | 95% CI |
|---|---:|---:|---:|
| No-effect / approach | 74 | **+0.00662** | [−0.00330, +0.02127] |
| Contact onset | 70 | −0.00738 | [−0.02324, +0.00839] |
| Active manipulation | 65 | −0.01720 | [−0.04860, +0.00210] |
| Placement / late effect | 66 | −0.00257 | [−0.01205, +0.00542] |

No single phase is individually significant. The direction is nevertheless
informative: GeoEffect trends better once interaction starts, while the
no-effect phase trends worse. The active-manipulation mean is partly driven by
large corrected failures—its median delta is slightly positive—so it is not a
uniform phase-wide gain.

On the 181 paired states with nonzero physical demonstration motion, mean
closure improves by `−0.01024`, but the median is only `−0.00095` and the
task-level sign-flip test is not significant. This again indicates concentrated
rather than universal gains.

By suite, the largest closure trend is LIBERO-Spatial (`−0.01190`, bootstrap
CI `[−0.02419,−0.00109]`); LIBERO-10 is slightly worse (`+0.00248`). The other
suites have small, uncertain improvements.

This pattern supports future use of motion informativeness/reliability
weighting, but does not by itself authorize a new training experiment.

## 9. The V1 3D confidence gate is not calibrated for this audit

High-confidence 3D coverage is:

- ImageWAM: 40/320;
- GeoEffect: 44/320;
- paired intersection: 37/320;
- ImageWAM-only / GeoEffect-only valid: 3 / 7;
- exact paired coverage p = 0.344.

More importantly, “high confidence” does not mean accurate translation here:

- median 3D closure is about 12.6 cm for both models;
- 72.5% of ImageWAM and 68.2% of GeoEffect high-confidence estimates exceed
  10 cm closure error;
- teacher confidence has almost no correlation with closure error
  (`r≈−0.06` and `r≈−0.11`).

The audited Goal task08 outlier is
`libero_goal__task08__no_effect_approach__s2`. The visual teacher predicts
`[+0.121,−0.012,+0.096] m` (norm 15.5 cm), while both execution and demo
translation are zero. It passes because:

- both predicted masks are marked valid;
- their confidences are 0.559 and 0.883;
- the independently reconstructed current and endpoint hulls each look
  internally supported;
- the V1 cycle-consistency check is disabled.

Thus the gate scores internal mask/hull support, not correctness of the
cross-time displacement. Two individually plausible hulls can still subtract
to a false translation. This is a real motivation for relative-translation and
solution-sharpness checks in Fast V3, but the present audit cannot claim that
Fast V3 improves policy performance.

## 10. Closed-loop success prediction is unavailable

The phase-balanced identities are demonstration-trajectory snapshots used for
fixed open-loop diagnostic forks. They do not carry matched closed-loop episode
success labels. Existing Standard LIBERO success results cannot be joined to
these intermediate identities without inventing a correspondence.

Therefore ROC-AUC, PR-AUC, and “effect consistency predicts success better than
pixel fidelity” are not reported. The existing overall success rates remain
separate context, not labels for this audit.

## 11. Automatically selected qualitative evidence

All cases were ranked from metrics before visual inspection. Full lists are in
`formal_analysis/qualitative_cases.json`.

Recommended examples:

1. **Large ImageWAM visual failure corrected by GeoEffect** —
   `libero_spatial task05 / active_manipulation / s1`. ImageWAM hallucinates a
   large target displacement in the wrist view (`E_closure=0.906`), while
   GeoEffect gives `0.0105` on the same state.
2. **Visual Good / Action Bad** — `libero_object task02 /
   no_effect_approach / s1`: `E_visual=0.0027`, `E_action=0.1254`.
3. **Visual Bad / Action Good** — `libero_goal task03 / contact_onset / s2`:
   `E_visual=0.2876`, `E_action=0.0219`.
4. **Opposite consequence direction** — `libero_object task03 /
   contact_onset / s1`: visual-demo cosine `+0.751`, executed-demo cosine
   `−0.931`.
5. **Goal task08 3D false positive** — the no-effect outlier described above.

These examples establish existence, not frequency. Frequency claims must use
the tables above.

## 12. Answers to the six research questions

### Q1. Is future visual quality equivalent to action quality?

No. They are moderately correlated, not equivalent.

### Q2. Does Visual Good / Action Bad occur?

Yes: 8 ImageWAM and 10 GeoEffect task-local extreme cases.

### Q3. Does Visual Bad / Action Good occur?

Yes: 7 cases for each model under arm-local thresholds.

### Q4. Can imagined and executed futures imply different object consequences?

Yes in 2D effect space, including automatically found opposite-direction
cases. Exact 3D frequency is not trustworthy with the V1 estimator.

### Q5. Does GeoEffect reduce the mismatch?

Not conclusively. It significantly improves visual-to-demo effect grounding,
but 2D closure only trends better and extreme mismatch counts do not fall.

### Q6. Is effect consistency a better predictor of closed-loop success?

Unanswered because these probes have no matched closed-loop success label.

## 13. Paper recommendation

Use this analysis as a careful mechanism diagnostic:

- show that target-region quality is more action-relevant than global image
  fidelity;
- show real Q2/Q3 decoupling examples;
- report GeoEffect's significant `E_visual` improvement;
- describe closure improvement as a trend, not a proved universal effect;
- do not claim that GeoEffect reduces mismatch rate or that closure predicts
  success better until new evidence exists;
- keep the unreliable V1 3D gate as a limitation and motivation for improved
  teacher confidence.

The evidence level is:

```text
PARTIAL_MISALIGNMENT_EVIDENCE
```

## 14. Reproducible outputs

- Formal statistics:
  `artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3/formal_analysis/formal_statistics.json`
- Paired per-identity table:
  `artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3/formal_analysis/paired_identity_metrics.csv`
- Automatically ranked cases:
  `artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3/formal_analysis/qualitative_cases.json`
- Figures:
  `artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3/formal_analysis/figures/`
- Reproduction script:
  `scripts/analysis/analyze_future_action_full320_statistics.py`

```text
OFFLINE_MISALIGNMENT_AUDIT_COMPLETE
```
