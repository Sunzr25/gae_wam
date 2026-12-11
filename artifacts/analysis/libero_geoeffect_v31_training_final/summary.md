# GeoEffect V1 / V3 / V3.1 training comparison

| Metric | V1 from-start | V3 hard-off staged | V3.1 gradient-coupling |
|---|---:|---:|---:|
| edit_to_teacher | 0.0298505 | 0.0344564 | 0.0316842 |
| action_to_teacher | 0.0461267 | 0.0502455 | 0.0469475 |
| geo_2d_edit | n/a | 0.0320238 | 0.0291713 |
| geo_2d_action | n/a | 0.048995 | 0.0456812 |
| geo_3d_edit | n/a | 0.0579812 | 0.0559782 |
| geo_3d_action | n/a | 0.0624109 | 0.058299 |
| matched_vs_shuffled_action_gap | 0.0901446 | 0.0896792 | 0.0931772 |
| edit_action_disagreement | 0.0535871 | 0.0286871 | 0.0268723 |
| three_d_valid_ratio | 0.18552 | 0.190099 | 0.188614 |
| three_d_effective_weight | 1.30143 | 1.4513 | 1.45451 |
| exposure/nominal | 693.5 | 486.159 | 694.4 |
| exposure/lr_weighted_head | 0.035048955 | 0.017036638 | 0.0351 |
| exposure/lr_weighted_backbone | 0.035048955 | 0.017036638 | 0.0264 |

Exposure source is exact for V3.1 when cumulative trainer metrics are present; historical V1/V3 values are integrated over logged optimizer-step intervals.
