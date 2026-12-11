# Paper-matched GeoEffect vs ImageWAM on LIBERO

Protocol validation: **PASS**. Both checkpoints were evaluated with the same plain ImageWAM inference graph and exact paired initial states.

| Scope | Episodes | GeoEffect | ImageWAM | Delta | GeoEffect only | ImageWAM only |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 1000 | 97.80% | 98.20% | -0.40 pp | 15 | 19 |
| libero_10 | 250 | 96.40% | 96.80% | -0.40 pp | 7 | 8 |
| libero_goal | 250 | 98.40% | 98.40% | +0.00 pp | 4 | 4 |
| libero_object | 250 | 98.80% | 100.00% | -1.20 pp | 0 | 3 |
| libero_spatial | 250 | 97.60% | 97.60% | +0.00 pp | 4 | 4 |

Task-bootstrap 95% CI: [-1.50, +0.80] pp; exact paired McNemar p=0.6076.
