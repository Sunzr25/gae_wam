# Grounding-only fixed-checkpoint evaluation preparation

Evaluation seeds42/43/44, all from training seed42 final step34720.
Each seed: Standard40×25=1000 and Plus10030×1=10030; total33090.
Plain action-only ImageWAM graph, Qwen512, horizon16, replan12,10 denoising steps.

source.tar freezes evaluator/model code, configs and task manifests, plus the
read-only historical reference cache needed by nonroot launch/paired checking.
Workers use private extracted code, caches and tmux sockets. External model
weights, FLUX2 dependency, benchmark packages and assets retain explicit shared paths.

Launcher defaults to CPU plan. Formal run requires the exact Grounding-only
checkpoint, matching resolved recipe/stats and original training-complete marker.
No intermediate-checkpoint fallback. No automatic policy training, parent-model
rollouts, installers, shared-source patches or queue submission.

Prepared only: no GPU job, rollout or simulator step started. At preparation time
the Grounding-only run/final checkpoint are absent; Standard seed44 parent result
is also absent, so that pair's comparison remains deferred.

Commands: docs/experiments/grounding_only_eval_seeds42_43_44_20260907.md
