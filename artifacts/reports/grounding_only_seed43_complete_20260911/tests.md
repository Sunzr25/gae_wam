# CPU statistical regression record

Run on 2026-09-11, with CUDA disabled and no new rollouts.

Command: `CUDA_VISIBLE_DEVICES='' PYTHONPATH=.:src /data/user/mask3dimagewam/.target3d_venv/bin/python -m pytest -q tests/test_geoeffect_grounding_paired_20260907.py`

Result: **5 passed in 1.12s**.

The tests cover sign reversal of the effect and CI on swapping methods, invariant exact p, identical columns and zero discordance, duplicate/missing key errors, count reconciliation, and keeping the same original task in one cluster across evaluation seeds.

The seed43 analysis additionally checked all four benchmark/method marginal totals against completion audits; canonical rollout identities and logged protocol fields matched. Its pooled seed42+43 analysis checked checkpoint path, recorded checkpoint fingerprint, checkpoint step and training seed against the seed42 source manifest. Both overall pooled analyses have 40 original-task clusters, not 80 task-by-seed clusters.

These tests do not resolve the documented missing historical simulator/evaluator provenance. See README.md for that limitation.
