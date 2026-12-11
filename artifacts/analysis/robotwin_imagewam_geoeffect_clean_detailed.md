# RoboTwin ImageWAM vs GeoEffect detailed evaluation

## Clean

Contract: 15 tasks × 20 paired episodes; action horizon/replan = 16/16; inference steps = 10.

| Model | Success | Rate | Wilson 95% CI | Mean successful action steps | Timeout rate |
|---|---:|---:|---:|---:|---:|
| ImageWAM | 261/300 | 87.0% | 82.7%–90.3% | 242.8 | 13.0% |
| GeoEffect | 276/300 | 92.0% | 88.4%–94.6% | 264.9 | 8.0% |

Paired delta: **+5.0 pp**; wins/losses/ties = 24/9/267; exact McNemar p = 0.01353; task-stratified bootstrap 95% CI = [-0.3, +12.0] pp.

| Task | ImageWAM | GeoEffect | Delta | Wins | Losses |
|---|---:|---:|---:|---:|---:|
| adjust_bottle | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp | 0 | 0 |
| beat_block_hammer | 19/20 (95.0%) | 20/20 (100.0%) | +5.0 pp | 1 | 0 |
| blocks_ranking_size | 16/20 (80.0%) | 17/20 (85.0%) | +5.0 pp | 3 | 2 |
| dump_bin_bigbin | 19/20 (95.0%) | 20/20 (100.0%) | +5.0 pp | 1 | 0 |
| handover_block | 15/20 (75.0%) | 17/20 (85.0%) | +10.0 pp | 2 | 0 |
| open_microwave | 7/20 (35.0%) | 14/20 (70.0%) | +35.0 pp | 9 | 2 |
| pick_dual_bottles | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp | 0 | 0 |
| place_can_basket | 13/20 (65.0%) | 16/20 (80.0%) | +15.0 pp | 4 | 1 |
| place_cans_plasticbox | 20/20 (100.0%) | 19/20 (95.0%) | -5.0 pp | 0 | 1 |
| place_dual_shoes | 17/20 (85.0%) | 16/20 (80.0%) | -5.0 pp | 0 | 1 |
| place_phone_stand | 20/20 (100.0%) | 19/20 (95.0%) | -5.0 pp | 0 | 1 |
| press_stapler | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp | 0 | 0 |
| scan_object | 19/20 (95.0%) | 20/20 (100.0%) | +5.0 pp | 1 | 0 |
| stack_blocks_three | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp | 0 | 0 |
| stack_bowls_three | 16/20 (80.0%) | 18/20 (90.0%) | +10.0 pp | 3 | 1 |

| Task | ImageWAM successful-step mean | GeoEffect successful-step mean | ImageWAM timeouts | GeoEffect timeouts |
|---|---:|---:|---:|---:|
| adjust_bottle | 123.8 | 124.5 | 0 | 0 |
| beat_block_hammer | 113.7 | 113.0 | 1 | 0 |
| blocks_ranking_size | 454.1 | 488.5 | 4 | 3 |
| dump_bin_bigbin | 196.0 | 189.2 | 1 | 0 |
| handover_block | 273.0 | 274.8 | 5 | 3 |
| open_microwave | 786.9 | 864.4 | 13 | 6 |
| pick_dual_bottles | 104.6 | 104.2 | 0 | 0 |
| place_can_basket | 229.5 | 246.1 | 7 | 4 |
| place_cans_plasticbox | 237.8 | 236.1 | 0 | 1 |
| place_dual_shoes | 229.9 | 241.0 | 3 | 4 |
| place_phone_stand | 120.8 | 121.3 | 0 | 1 |
| press_stapler | 94.2 | 88.2 | 0 | 0 |
| scan_object | 182.3 | 180.3 | 1 | 0 |
| stack_blocks_three | 460.9 | 459.3 | 0 | 0 |
| stack_bowls_three | 463.9 | 460.2 | 4 | 2 |

Overall execution diagnostics:

| Model | Mean all steps | Median | P90 | Mean success steps | Mean failure steps | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| ImageWAM | 348.9 | 235.0 | 700.0 | 242.8 | 1059.0 | 39/300 |
| GeoEffect | 323.1 | 232.5 | 656.0 | 264.9 | 991.7 | 24/300 |

Action-step statistics are execution-efficiency diagnostics, not an independent task-success metric.
