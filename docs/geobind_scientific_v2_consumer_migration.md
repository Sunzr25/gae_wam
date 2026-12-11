# GeoBind scientific consumer contract (pair v2 / collection v3)

This note supersedes the legacy cache/archive sections of the older GeoBind
notes. It covers only the downstream scientific path:

`pair_manifest.json -> frozen cache v2 -> oracle archive v3 -> A0--A3 gate`.

## Fail-closed input contract

Scientific mode accepts only the canonical basename `pair_manifest.json`,
collector format `robotwin2_geobind_matched_intervention_v2`, and the exact
role-sidecar-v2 contract declared by that collector: format/version,
`role_sidecar_v2` directory, move-event schema version and SHA-256, dynamic
semantic-assignment provenance, and role-schema SHA-256. The producer and
exporter both validate these declarations; the exporter also rehashes and
reopens the selected sidecar manifest and arrays.

Scientific mode also requires the canonical `collection_manifest.json` with
format `robotwin2_geobind_matched_intervention_collection_v3` and
`scientific_ready=true`. The consumed pair set must exactly equal the
collection groups whose `scientific_eligible=true`; every selected group binds
its pair relative path and SHA-256. A standalone pair manifest is
development-only.

Collection v3 is externally bound to
`configs/eval/geobind_robotwin_candidate_preregistration_v2.json`, format
`robotwin2_geobind_candidate_preregistration_v2`, raw SHA-256
`f27983ca38c14b36a7593139a3d49e5c5271e09b4f8464f90352b1ebb89e5272`.
The preregistration and collection both freeze the effective per-task runtime
configuration, not only the common config filename:

| task | merged runtime config SHA-256 |
|---|---|
| `beat_block_hammer` | `511f4b70ee50751ad83eb104bc6a3c923fc8ee940b5076c1366d4a531117a111` |
| `handover_block` | `9f35fbe38005c9378c347664fcbea922f6a92a04d211116d0d4f69d44ce29798` |
| `place_cans_plasticbox` | `aaa50e178fb327a20d613d4875aa49d309877f33269db71a05f72e3108c5f68c` |
| `put_object_cabinet` | `dc0e15649011c28dff7e7e95f3abc6a58c1b9590bec81cca7087654b7ee4c98d` |

They also bind the type-aware candidate-failure policy. Planner/task failure
is terminal and advances the denominator; infrastructure failure aborts the
run for same-candidate retry; protocol failure aborts the collection pending a
protocol fix. Consumers must preserve those distinctions when validating the
ledger and must not reinterpret all failed attempts as eligible retries.

Consumers must reject a collection when this map, the preregistration digest,
or any selected pair's bound runtime-config identity differs. A pair that is
valid in isolation is insufficient.

Before any successful group is selected, consumers run the collector's shared
collection validator over the complete task x candidate-seed Cartesian
denominator, terminal outcome receipts, status counts, and acceptance rates.
This validation also applies when a development run supplies a collection;
only explicit development mode with no collection may bypass collection
binding.

There is no alternate-manifest fallback. Legacy pair v1, a rebuilt basename,
or a pair-v2 group bound to preregistration v1 is accepted only with the
explicit development flags. Such output has
`scientific_canonical=false` and `primary_eligible=false`; it cannot enter the
scientific gate.

Concretely, the r8 beat smoke and the first `primary_pilot3` collection attempt
belong to preregistration v1. They are historical development/camera
diagnostics only and must not be resumed or imported into collection v3. The
first eligible downstream source is a fresh r9-or-later directory collected
under preregistration v2.

## Estimands

The primary A2 estimand is `initial_state_layout_response` at frame 0, after
the common settle and before the first action. Only known, complete 16-step
action chunks that do not cross a semantic event are primary. A primary seed
group contains base, independently replanned sham, M shift, and G shift.
Mirror is optional stress-only evidence and is never primary.

Later event/progress samples use `trajectory_total_effect_auxiliary`. They may
support imitation or diagnostics, but are excluded from primary training,
model selection, gate metrics, splitting counts, and bootstrap counts.

For each observation at frame `t`, the expert target remains the native slice
`joint_action[t+1:t+17]`; tail padding is forbidden.

## Cache and archive schemas

Frozen cache schema 2 stores a many-to-one alignment table because one cached
base observation may serve several pairs. Every alignment row carries:

- sample-pair UID, member and shared base-group identity;
- pair/member intervention kind;
- estimand, primary eligibility, and anchor stage;
- action-event crossing value and whether it is known.

Scientific cache provenance is `frozen_imagewam_aligned_cache_v2`. Legacy
schema-1 caches require `--allow-development-legacy` at export time.

Oracle archive schema 3 propagates the same fields per pair member and uses
`robotwin_expert_replanned_v2`. It also records
`scientific_canonical=true`, collector format, and role-sidecar format/version.

Splits keep each task x seed / `base_group_id` intact. Scientific evidence
requires four tasks and at least 20 independent primary groups per task; frame
count never substitutes for seed count.

## Response semantics and gate

Let `y = expert_action - frozen_base_action`.

- Relation response is `y_intervention - y_base`, reported separately for
  M, G, and sham.
- Controlled physical response is
  `(y_physical - y_sham)` within the same `base_group_id`, reported separately
  for M and G. This vector is not labelled as an RMS difference or pooled
  difference-in-differences.
- A scalar `relation_target_rms - sham_relation_target_rms` is reported only
  as a noise-floor diagnostic.

M at frame 0 is the causal hard gate. G at frame 0 is an
observability/expected-near-zero negative control: `G ~= 0` does not fail
GeoBind and G is never pooled with M for a GO decision. Final G utility must
come from a policy G-ablation rollout. Per-action-dimension, left/right arm,
gripper-energy, and top-dimension diagnostics are reported for M and G. A
top-dimension energy share above 0.8 is a warning, not a filter. Bootstrap CIs
are unavailable, rather than fabricated, with fewer than two independent
groups.

## Scientific commands

Generate the instruction manifest from the same canonical manifest set:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/data/write_geobind_matched_instruction_manifest.py \
  --pair-root "$PAIR_ROOT" \
  --collection-manifest "$PAIR_ROOT/collection_manifest.json" \
  --pair-manifest-name pair_manifest.json \
  --output "$INSTRUCTION_MANIFEST"
```

Preflight, then remove `--preflight-only` and add `--output "$CACHE"`:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/data/produce_geobind_frozen_cache.py \
  --pair-root "$PAIR_ROOT" \
  --collection-manifest "$PAIR_ROOT/collection_manifest.json" \
  --pair-manifest-name pair_manifest.json \
  --checkpoint "$CHECKPOINT" \
  --dataset-stats "$DATASET_STATS" \
  --release-config "$RELEASE_CONFIG" \
  --flux2-model-path "$FLUX2_MODEL_PATH" \
  --ae-model-path "$AE_MODEL_PATH" \
  --flux2-src-path "$FLUX2_SRC_PATH" \
  --qwen3-model-path "$QWEN3_MODEL_PATH" \
  --instruction-manifest "$INSTRUCTION_MANIFEST" \
  --sim-task robotwin_flux2_klein_4b_base_clean_imagewam \
  --seed 42 \
  --preflight-only
```

Export and validate the archive:

```bash
PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/data/export_geobind_oracle_archive.py \
  --pair-root "$PAIR_ROOT" \
  --collection-manifest "$PAIR_ROOT/collection_manifest.json" \
  --pair-manifest-name pair_manifest.json \
  --frozen-cache "$CACHE" \
  --output "$ORACLE"

PYTHONPATH=src:. ../.target3d_venv/bin/python \
  scripts/analysis/run_geobind_oracle_gate.py \
  --archive "$ORACLE" \
  --output "$CONTRACT_REPORT" \
  --test-task beat_block_hammer \
  --validation-task handover_block \
  --contract-only
```

Run every held-out task at optimization seeds 13, 29, and 47 for a paper
claim. A single fold is diagnostic only.
