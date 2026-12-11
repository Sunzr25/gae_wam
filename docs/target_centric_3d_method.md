# Target-Centric 3D ImageWAM

## 1. Method objective

The method augments ImageWAM with a small set of persistent,
language-conditioned target tokens. It is designed to improve action
prediction rather than to produce a dense scene reconstruction.

The standard policy input is:

```text
multi-view RGB + language + proprioception + camera K/T
```

Standard inference does not call SAM or a depth model and does not consume a
mask, sensor depth, pseudo-depth, point cloud, or dense reconstructed scene.
Target-only masks and monocular relative depth are offline training
supervision.

## 2. Shared visual prefix

ImageWAM first computes its normal FLUX.2 stable-prefix visual features. The
target branch reuses those features instead of running another image backbone.
The composed image is split back into per-camera feature maps using the
dataset's explicit view layout:

- LIBERO and Astribot: two or three horizontal views;
- RoboTwin: head view above the two wrist views;
- missing cameras: represented by `view_valid=false`.

This makes the 2D and 3D variants share the same visual information and keeps
their comparison controlled.

## 3. Target proposals and sparse 3D refinement

A language-conditioned attention head predicts target evidence on each
low-resolution view feature map. Eight learned target queries aggregate this
evidence.

In `target_3d` mode, each query obtains a coarse world-space reference from
calibrated camera rays. Two deformable refinement layers then:

1. predict a bounded world-space reference update from the current token;
2. apply the update and project the new reference into every valid camera;
3. sample four nearby feature locations per view at that new reference;
4. normalize the sampled descriptors per view;
5. aggregate them using visibility and uncertainty to update the token.

The reference update is limited to a small configurable range. This is a
sparse, object-centric operation over eight references, not a dense 3D
reconstruction. Moving the reference before sampling is important: the token,
returned reference, hard visibility, cross-view loss, and mask projection all
refer to the same final spatial location.

A **3D reference** and a **3D token** are different quantities. The reference
is a world-space `(x,y,z)` sampling anchor: it says where to project and sample.
The token is a 256-dimensional descriptor fused from the sampled multi-view
features: it says what target/action-relevant information is present there.
References drive projection and geometry losses; tokens are converted to the
K/V consumed by the Action Expert.

The module returns:

```python
TargetModuleOutput(
    current_tokens,       # [B, 8, 256]
    current_reference,    # [B, 8, 3], world coordinates
    current_uncertainty,  # [B, 8, 3]
    current_visibility,   # [B, 8]
    future_tokens,        # [B, 8, 256] or None
    future_reference,     # [B, 8, 3] or None
    projected_masks,      # training only
)
```

`target_2d` uses the same queries, view features, token count, future-token
predictor, and Action Expert interface, but does not lift references into
world coordinates. `none`, `target_2d`, and `target_3d` therefore provide a
direct ablation of target conditioning and 3D geometry.

## 4. Temporal state

The current target state is returned after each action replan and can seed the
next replan. A lightweight predictor produces future target tokens from the
current tokens, language context, and action-time representation. The method
does not autoregressively decode full future masks.

Training may provide a first-frame target-only mask, with dropout, as a query
prior. Standard inference omits it. This makes the first-frame mask an
explicit ablation rather than a deployment dependency.

## 5. Action Expert conditioning

Current and future target tokens are projected once per replan into reusable,
per-layer target K/V caches. They are kept separate from the original
image-editing prefix cache. At Action Expert layer \(l\):

\[
O_l = O_l^{edit} + \tanh(\gamma_l) O_l^{target}.
\]

Every \(\gamma_l\) and the per-layer K/V affine residuals are zero-initialized.
The disabled target path therefore preserves legacy behavior, while training
can gradually introduce the target residual.

The all-layer variant performs an independent target attention at all 25
FLUX.2 layers. The strict checkpoint-compatible endpoint injects only at
global layer 0, uses an 8×8 target feature grid, and skips refinement/future
prediction at runtime while retaining their checkpoint parameters. Inactive
KV entries are `None`, so their attention kernels are actually skipped.

## 6. Supervision

There is no ground-truth 3D-token coordinate label and no separate 3D teacher.
The 3D representation is learned indirectly and jointly:

1. offline target-only SAM masks supervise masks rendered by projected
   references;
2. calibrated K/T requires a reference to project consistently into all valid
   views;
3. cross-view sampled-feature consistency encourages the views to describe the
   same object location;
4. differentiable soft-frustum barriers pull current and future references
   back from image boundaries or behind-camera regions where hard visibility
   would otherwise provide no gradient;
5. training-only relative pseudo-depth constrains near/far ordering without
   imposing metric scale;
6. the action loss backpropagates through target K/V, tokens, sampling, and
   references, making the representation task-driven;
7. repulsion, update regularization, visibility diagnostics, and uncertainty
   calibration prevent
   collapsed or unstable references.

Thus the supervision is best described as mask-anchored, multi-view
geometry-constrained, action-driven implicit 3D token learning.

The training objective combines:

| Term | Default weight |
| --- | ---: |
| action denoising | 1.00 |
| future RGB | 0.50 |
| current target-mask projection | 0.20 |
| future target-mask projection | 0.20 |
| cross-view feature consistency | 0.10 |
| current-reference soft frustum | 0.05 |
| future-reference soft frustum | 0.05 |
| pseudo-depth weak prior | 0.05 |
| token repulsion | 0.01 |
| reference-update regularization | 0.01 |
| uncertainty calibration | 0.01 |

Target masks contain the task object only; robot arms and grippers are not
added. The mask projection heads are low-resolution auxiliary heads and are
not executed during standard action inference.

Depth Anything V2 Small is run offline on every fourth LIBERO frame. Its
relative checkpoint predicts inverse-depth ordering, so the stored score is
negated to align its numeric direction with camera-z. Because monocular
relative depth has independent scale and shift ambiguity in every image, the
weak loss normalizes predicted camera-z and the pseudo target separately for
each view before averaging valid views. It does not impose a fabricated
cross-camera absolute scale.

## 7. Camera geometry and variable view count

All matrices use OpenCV coordinates:

\[
\tilde p \sim K\,T_{world\rightarrow camera}\,\tilde X_{world}.
\]

LIBERO uses an arena/task-specific external camera and a dynamic wrist camera
composed from per-frame end-effector pose and a fixed measured
end-effector-to-camera transform. RoboTwin and Astribot use the same sidecar
contract with three or two valid views. Camera dropout during training exposes
the model to three-, two-, and one-view cases; cross-view losses are disabled
when fewer than two valid views remain.

No camera transform is guessed. RoboTwin target-3D training remains blocked
until its offline dataset has aligned per-frame K/T.

## 8. Runtime evidence and open decision

On one A800, with one real LIBERO sample, action horizon 16, ten denoising
steps, 20 warmups, and 100 measured replans:

| Variant | P50 | P95 |
| --- | ---: | ---: |
| ImageWAM baseline | 271.55 ms | 281.42 ms |
| target 2D, all layers | 371.37 ms | 394.39 ms |
| target 3D, all layers | 371.32 ms | 397.01 ms |
| strict efficient target 3D | 295.61 ms | 307.00 ms |

The sparse 3D lifting/refinement adds no measurable median latency beyond the
2D target path. The all-layer independent target attention adds 36.74% to
baseline P50. The strict endpoint lowers the measured increment to 26.21 ms
(9.73%) but still misses the original 5% gate. Profiling attributes most of
the remaining cost to eager target-token construction kernels rather than the
single target-attention layer. The strict endpoint must be evaluated for
policy success and must not silently replace the full research model.
