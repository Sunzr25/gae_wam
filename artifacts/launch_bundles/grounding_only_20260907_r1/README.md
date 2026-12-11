# Grounding-only single-run launch bundle

Frozen current implementation plus the evaluated mother's resolved config.
Only `model.geometric_effect.alignment.agreement_weight: 0.5 -> 0.0`, output
directory, and experiment name differ. No finite-boundary candidate is integrated;
teacher/loss behavior otherwise follows the existing implementation.

8 GPUs, training seed42, Qwen512, 1712 demonstrations / 277713 frames, global
batch80, bf16, 10 epochs / 34720 steps, ZeRO1, raw FLUX2 + ActionDiT initialization.
The mother's native training diagnostics are retained; no LIBERO/Plus rollout
or post-training evaluation is appended. Resume/retry is never automatic.

`source.tar` freezes `src`, the training entrypoint, Accelerate/DeepSpeed configs,
and the standalone child config. The launcher extracts it into the new run and
imports that copy; subsequent working-tree edits cannot change this run's code.
This preserves the present source, not a recovered 2026-08-24 source snapshot.

Training output:
`/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1`

Launcher:
`scripts/flux2/run_libero_grounding_only_34720_8gpu.sh`

Use the existing persistent queue to append after current work. This bundle's
preparation does not enqueue or launch anything. Newly created run directories
and logs use umask022; no existing directories or historical results are chmoded.
