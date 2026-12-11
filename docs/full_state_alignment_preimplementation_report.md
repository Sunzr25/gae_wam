# FullStateAlign-WAM preimplementation report

Date: 2026-09-03

## 1. Purpose

This arm is a high-dimensional causal control for GeoEffect.  It tests whether
the benefit of GeoEffect requires its compact object-effect target, or whether
aligning the edit and action branches to a dense representation of the whole
future observation is sufficient.

The comparison is:

| Arm | Shared target |
|---|---|
| ImageWAM | none beyond the original image/action objectives |
| DirectAlign | edit/action agreement without an external target |
| GeoEffect | compact analytic object effect: per-view 2D effect plus sparse 3D translation |
| FullStateAlign-WAM | dense full-endpoint FLUX VAE latent grid |

This implementation is intentionally named **FullStateAlign-WAM**, not
“SG-WAM reproduction.”  SG-WAM uses frozen VGGT features, learnable dynamics
tokens, an action-conditioned predictor, and an EMA policy target.  The present
control adopts the relevant *full future representation alignment* question,
but it does not claim to reproduce that architecture.

Reference: <https://arxiv.org/html/2608.01397>

## 2. Why the first control uses a fixed VAE target

The target is the demonstrated endpoint already encoded by ImageWAM's frozen
FLUX autoencoder.  It is detached from autograd.  This has three useful
properties for the causal comparison:

1. it is a dense whole-image target rather than a projection into GeoEffect's
   low-dimensional effect space;
2. it cannot collapse with a learned target encoder;
3. it adds no external model, data generation, or inference-time component.

An EMA/VGGT implementation would simultaneously change target semantics,
teacher capacity, architecture, and compute.  It remains a possible stronger
follow-up, not part of this first control.

## 3. Model and dataflow

For every ordinary ImageWAM training pair:

```text
current RGB ---- frozen FLUX VAE ---- current latent grid C
demo endpoint -- frozen FLUX VAE ---- target latent grid F* (stop-gradient)

ImageWAM edit prediction ------------ clean endpoint estimate F_edit
ImageWAM action prediction ---------- clean action chunk A_hat

C + A_hat -- action-conditioned transition predictor --> F_action

pool2d(F_edit)   ----> F*
F_action         ----> F*
pool2d(F_edit) <-----> F_action
```

LIBERO's two 224x224 camera images are concatenated horizontally.  The native
FLUX latent grid is pooled with a true two-dimensional operation to an 8x16
grid, retaining all 128 VAE channels at every location.  This preserves the
left/right camera topology.  It is not converted into a centroid, pose,
translation, mask, or GeoEffect vector.

The action-conditioned prediction is structurally forced to use action:

```text
F_action = pool(C) + P(C, A_hat) - P(C, 0)
```

Thus a zero action yields exactly the current state.  The predictor cannot
solve the auxiliary task solely by forecasting from visual context.

## 4. Objective

With Smooth-L1 distance `D`:

```text
L_full = D(F_edit, F*)
       + D(F_action, F*)
       + 0.5 * D_symmetric(F_edit, F_action)

L_total = L_image + L_action + lambda_full * L_full
```

The screen uses `lambda_full=0.02` only as a provisional starting point.  Its
raw scale is not assumed to match GeoEffect's raw loss scale.  A formal run
requires checking loss and gradient scale in the first 100--500 steps.

## 5. Inputs and outputs

### Training inputs

- current FLUX VAE tokens `[B, N, 128]`;
- predicted clean endpoint tokens `[B, N, 128]`;
- predicted clean action chunk `[B, H, A]`;
- demonstrated endpoint FLUX VAE tokens `[B, N, 128]`;
- FLUX image IDs, used to recover the native two-dimensional grid;
- action/endpoint padding validity.

No mask, camera calibration, depth, 3D sidecar, or new annotation is used.

### Training outputs

- edit full-state estimate `[B, 128, 128]` for LIBERO;
- action-conditioned full-state estimate `[B, 128, 128]`;
- fixed endpoint target `[B, 128, 128]`;
- the three auxiliary loss terms and action-use diagnostics.

### Inference

The auxiliary module is not called.  The policy continues to use the original
ImageWAM action inference graph.  A checkpoint may be loaded with the ordinary
ImageWAM evaluation config; the training-only module is ignored.

## 6. Diagnostics

The training log contains:

- `loss/edit_to_full_state`;
- `loss/action_to_full_state`;
- `loss/edit_action_full_state_agreement`;
- `target_change_rms`;
- `copy_current_error`;
- `action_improvement_over_copy`;
- `shuffled_action_error` and `true_vs_shuffled_action_gap`;
- `null_action_error` and `true_vs_null_action_gap`;
- sample validity, noise-band validity, latent/action RMS, and input-grid size.

The essential anti-shortcut checks are:

1. `true_vs_shuffled_action_gap > 0`;
2. `action_improvement_over_copy > 0`;
3. the action-to-full-state error decreases without destabilizing the original
   image/action losses.

If these fail, a closed-loop score from this arm would not answer the intended
question because the auxiliary transition model did not learn action-specific
future consequences.

## 7. Files changed

- `src/gae_wam/models/backbones/full_state_alignment.py`: dense target,
  action-conditioned transition predictor, losses, diagnostics.
- `src/gae_wam/models/backbones/imagewam.py`: opt-in construction, clean
  prediction extraction, spatial-grid recovery, loss integration, checkpoint
  save/load, trainable policy registration.
- `src/gae_wam/runtime.py`: Hydra/runtime configuration plumbing.
- `src/gae_wam/trainer.py`: separate optimizer parameter group.
- `configs/train.yaml`: optional auxiliary learning-rate field.
- `configs/model/full_state_alignment_imagewam_flux2_klein_4b.yaml`: model
  contract.
- `configs/task/libero_flux2_klein_4b_full_state_alignment_screen_imagewam.yaml`:
  short from-init LIBERO screen.
- `scripts/flux2/run_libero_full_state_alignment_screen_8gpu.sh`: preflight and
  eight-GPU screen launcher.
- `tests/test_full_state_alignment.py`: module, gradient, config, and optimizer
  tests.

## 8. Compatibility and validation

- FullStateAlign is disabled unless its new config explicitly enables it.
- It is mutually exclusive with GeoEffect and mask prediction in this causal
  arm.
- Existing V1/V2/V3 GeoEffect and ImageWAM config semantics are unchanged.
- Checkpoints save the auxiliary architecture contract and reject incompatible
  state-grid/width/depth settings when resuming the same arm.
- Ordinary inference can ignore the training-only module.

Validation completed:

```text
python -m py_compile: PASS
module/config/integration pytest: 16 passed
broader GeoEffect regression:    57 passed, 2 stale-test failures (see below)
Hydra launcher preflight: PASS
bash syntax check: PASS
```

The two broader-regression failures are historical V3.1 tests that still
assert no formal V3.1 launcher may exist.  The user subsequently authorized
that launcher and it is now present.  Neither failure executes or references
FullStateAlign; the relevant V1/V2 and integration regression tests pass.

No formal training or rollout was started.

## 9. Recommended experiment sequence (not executed)

### Gate A: 500-step learnability screen

Run the launcher with `STEPS=500`.  Inspect numerical stability, original
ImageWAM losses, action-to-target learning, shuffled-action gap, and improvement
over the copy-current baseline.

### Gate B: 2,500-step mechanism screen

Only if Gate A shows non-degenerate action conditioning, continue with the
default 2,500-step screen.  Compare training curves against same-initialization
ImageWAM and GeoEffect at matched steps.  This is not yet a paper success-rate
claim.

### Gate C: paper-matched full training

Only if Gate B passes, run the same 10-epoch/34,720-step LIBERO contract used by
the retrained ImageWAM and GeoEffect arms, followed by identical standard
LIBERO and LIBERO-Plus evaluation seeds.  Total policy-training budget must be
matched.

The final scientific comparison should report both policy success and whether
FullStateAlign genuinely uses action.  If it matches GeoEffect, compact effect
supervision is not necessary.  If it learns full-state alignment but does not
match GeoEffect downstream, that supports the claim that task-relevant compact
consequences are a more efficient grounding target than reconstructing the
whole future state.

## 10. Risks

- Most pixels/latents are unchanged background, so a full-state target can be
  dominated by copy-current behavior.  This is a scientifically meaningful
  limitation of the control, and is measured rather than hidden.
- The provisional auxiliary weight is not scale-matched yet.
- The 8x16 VAE grid is a dense representation of the full endpoint, but not a
  pixel-perfect decoded reconstruction objective.
- This first control does not include VGGT semantics or EMA targets, so it must
  not be described as an SG-WAM reproduction.

## 11. Prepared command (not executed)

```bash
cd /data/user/mask3dimagewam/maskimagewam && STEPS=500 bash scripts/flux2/run_libero_full_state_alignment_screen_8gpu.sh
```
