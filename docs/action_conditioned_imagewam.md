# Action-Conditioned ImageWAM

## Scope

This implementation transfers the clean-action-conditioning mechanism of
SelfWAM to ImageWAM's endpoint image-editing objective. It is deliberately
named **SelfWAM-style action-conditioned ImageWAM**, not “SelfWAM”: ImageWAM
predicts a future endpoint image rather than a video, and this arm does not use
SelfWAM's robot self-mask target.

The arm is a controlled attribution baseline. It uses no target mask, target
geometry, depth, Target3D, GeoAlign, or GeoEffect sidecar.

## Training graph

For every demonstration sample, the model constructs two action streams using
the same ActionDiT weights:

1. `noisy_action`: the standard flow-matching policy stream. It predicts the
   clean demonstrated action and receives the normal action loss.
2. `clean_action`: a duplicate of the demonstrated action encoded at normalized
   flow time `t=0`. It is a conditioning stream only and receives no direct
   action loss.

The FLUX.2 MoT sequence is:

```text
[text | current-image/reference | noisy target image | noisy action | clean action]
```

Its directed attention contract is:

| Query stream | May read |
|---|---|
| text/current image | text + current image |
| noisy target image | text + current image + target self + clean action |
| noisy action | text + current image + noisy action self |
| clean action | text + current image + clean action self |

Consequently, the future-image loss can train an action-specific consequence
model through the clean-action path, while the policy cannot recover its label
from either the clean action or future target image. Padded action tokens and
padded action dimensions are zeroed; padded clean-action keys are masked.

There are no new learned parameters. The additional stream reuses ActionDiT,
so image-edit loss gradients update the shared action/video transformer blocks.
The action loss has exactly zero gradient through clean-action K/V by
construction.

## Inference

- **Closed-loop policy:** unchanged action-only ImageWAM inference. No clean
  action, image editor, mask model, or geometry module is invoked, so this arm
  adds no algorithmic action-only latency.
- **Optional consequence image:** ImageWAM first predicts an action, or accepts
  a supplied candidate action, and then conditions endpoint editing on that
  action. This mode can generate counterfactual endpoint images for different
  candidate actions.

Any policy gain is therefore an indirect joint-training effect on shared
weights. The clean demonstrated action is never available to the deployed
policy. If closed-loop performance does not improve while action sensitivity
does, the correct conclusion is that consequence modeling improved without
transferring enough benefit to control—not that action labels were used online.

## Fair RoboTwin comparison

The fixed experiment matches the resolved 15-task ImageWAM arm on:

- the same released RoboTwin ImageWAM initialization;
- the same 15 tasks and 50 clean demonstrations per task;
- the same episode-level split and Qwen cache;
- batch `8 GPUs × 6 samples × 8 accumulation = 384`;
- cosine schedule, optimizer LRs, five data epochs, and `2,345` steps;
- disabled geometric crop/rotation and identical remaining RGB augmentation;
- the exact same 20 clean and 20 randomized rollout seeds per task.

The only allowed architecture difference is:

```yaml
action_conditioned_edit:
  enabled: true
  architecture_version: clean_action_kv_v1
  clean_action_timestep: 0.0
```

The runner compares the fully trained arm against the matched clean-adapted
ImageWAM checkpoint. It does not compare against the untouched release as the
primary attribution, because that would confound architecture with additional
fine-tuning.

## Commands

Configuration and artifact preflight only:

```bash
cd /data/user/mask3dimagewam/maskimagewam
ACTION_CONDITIONED_PREFLIGHT_ONLY=true bash scripts/flux2/run_robotwin_action_conditioned_scaleup15_epoch5_8gpu.sh
```

Eight-GPU train + clean/random evaluation + paired comparison:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_robotwin_action_conditioned_scaleup15_epoch5_8gpu.sh
```

The runner is resumable and reuses a complete final checkpoint/evaluation. A
partial evaluation is fail-closed and must be inspected rather than silently
overwritten.

## Validation status

- Directed attention and gradient-isolation tests pass.
- Full fake-MoT integration verifies that perturbing clean action changes image
  tokens but leaves policy-action tokens bit-identical.
- Hydra configuration and matched-training contract preflight pass.
- A real RoboTwin three-camera batch completed model forward and backward on
  one A800. The subsequent single-GPU Adam-state allocation OOM is expected for
  the 4B full-parameter model; the formal run uses the matched eight-GPU ZeRO-1
  optimizer-state sharding.

## Required result interpretation

Closed-loop success is the policy endpoint. It should be accompanied by a
mechanism check using the same observation with scaled or perturbed candidate
actions: the generated endpoint should change in the commanded direction while
unrelated background remains stable. This distinguishes genuine
action-conditioned consequence learning from a generic future-image prior.

Reference: [SelfWAM: A Self-Grounded Unified World Action Model for Fast Robot
Control](https://arxiv.org/abs/2608.00725).
