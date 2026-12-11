# Paper-matched GeoEffect vs ImageWAM on LIBERO

Protocol validation: **PASS**. Both checkpoints were evaluated with the same plain ImageWAM inference graph and exact paired initial states.

| Scope | Episodes | GeoEffect | ImageWAM | Delta | GeoEffect only | ImageWAM only |
|---|---:|---:|---:|---:|---:|---:|
| Overall | 1000 | 97.80% | 97.20% | +0.60 pp | 24 | 18 |
| libero_10 | 250 | 96.40% | 94.40% | +2.00 pp | 12 | 7 |
| libero_goal | 250 | 98.40% | 97.20% | +1.20 pp | 6 | 3 |
| libero_object | 250 | 98.80% | 100.00% | -1.20 pp | 0 | 3 |
| libero_spatial | 250 | 97.60% | 97.20% | +0.40 pp | 6 | 5 |

Task-bootstrap 95% CI: [-0.80, +2.10] pp; exact paired McNemar p=0.4408.
