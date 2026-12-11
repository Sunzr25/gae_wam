# RoboTwin evaluation seed43 完整结果

核验时间（UTC）：2026-09-19T11:26:04.971127+00:00

两模型均为 training seed42、各自最终 step030000；这是原始 ImageWAM / EffectWAM，**不是调参后的 E1 或 E3**。每模型 Clean 5000、Random 5000，全部50任务，每任务每条件100次。

| 条件 | ImageWAM | EffectWAM | EffectWAM − ImageWAM |
|---|---:|---:|---:|
| clean | 4101/5000 (82.02%) | 4201/5000 (84.02%) | +2.00 pp |
| random | 858/5000 (17.16%) | 738/5000 (14.76%) | -2.40 pp |
| Clean/Random 等权平均 | 49.59% | 49.39% | −0.20 pp |

来源规则：Clean 取原作业全部50任务；Random 前20任务取原作业、后30任务固定取新分片，旧作业重复计算不计入，不择优。所有200个 task×condition×method 单元均已核对100条原始记录、episode/scene-seed无重复、成功数与该任务的结果文件一致；无缺项。

限制：沿用历史 expert admission 协议，同 evaluation seed 并不保证两模型逐rollout初态严格配对；此处为完整描述性成功率，不是显著性或多training-seed结论。不能与 E3 的 fixed-10 r2 开发集直接拼表。

## 50任务明细

每个数字同时是成功条数 /100及成功率百分数；差值单位为百分点。

| Task | ImageWAM Clean | EffectWAM Clean | Δ Clean | ImageWAM Random | EffectWAM Random | Δ Random |
|---|---:|---:|---:|---:|---:|---:|
| adjust_bottle | 100 | 100 | 0 | 17 | 13 | -4 |
| beat_block_hammer | 91 | 98 | +7 | 5 | 11 | +6 |
| blocks_ranking_rgb | 98 | 97 | -1 | 2 | 5 | +3 |
| blocks_ranking_size | 62 | 84 | +22 | 2 | 3 | +1 |
| click_alarmclock | 100 | 99 | -1 | 43 | 24 | -19 |
| click_bell | 100 | 100 | 0 | 50 | 29 | -21 |
| dump_bin_bigbin | 90 | 92 | +2 | 82 | 70 | -12 |
| grab_roller | 99 | 98 | -1 | 9 | 10 | +1 |
| handover_block | 15 | 41 | +26 | 3 | 2 | -1 |
| handover_mic | 98 | 99 | +1 | 5 | 3 | -2 |
| lift_pot | 100 | 100 | 0 | 1 | 0 | -1 |
| move_can_pot | 85 | 82 | -3 | 2 | 2 | 0 |
| move_playingcard_away | 99 | 99 | 0 | 4 | 5 | +1 |
| move_stapler_pad | 33 | 31 | -2 | 0 | 0 | 0 |
| hanging_mug | 47 | 46 | -1 | 2 | 3 | +1 |
| open_laptop | 87 | 90 | +3 | 5 | 4 | -1 |
| open_microwave | 75 | 73 | -2 | 8 | 10 | +2 |
| pick_diverse_bottles | 73 | 81 | +8 | 35 | 47 | +12 |
| pick_dual_bottles | 92 | 98 | +6 | 45 | 56 | +11 |
| place_a2b_left | 78 | 81 | +3 | 7 | 8 | +1 |
| place_a2b_right | 68 | 68 | 0 | 2 | 8 | +6 |
| place_bread_basket | 92 | 91 | -1 | 19 | 15 | -4 |
| place_bread_skillet | 91 | 89 | -2 | 15 | 13 | -2 |
| place_can_basket | 74 | 82 | +8 | 13 | 15 | +2 |
| place_cans_plasticbox | 95 | 94 | -1 | 10 | 1 | -9 |
| place_container_plate | 100 | 100 | 0 | 27 | 21 | -6 |
| place_dual_shoes | 72 | 78 | +6 | 10 | 8 | -2 |
| place_empty_cup | 100 | 100 | 0 | 8 | 6 | -2 |
| place_fan | 74 | 78 | +4 | 0 | 1 | +1 |
| place_burger_fries | 98 | 98 | 0 | 10 | 1 | -9 |
| place_mouse_pad | 52 | 53 | +1 | 0 | 0 | 0 |
| place_object_basket | 75 | 75 | 0 | 14 | 8 | -6 |
| place_object_scale | 68 | 77 | +9 | 5 | 6 | +1 |
| place_object_stand | 96 | 94 | -2 | 33 | 29 | -4 |
| place_phone_stand | 97 | 95 | -2 | 5 | 5 | 0 |
| move_pillbottle_pad | 99 | 99 | 0 | 3 | 3 | 0 |
| place_shoe | 84 | 84 | 0 | 12 | 7 | -5 |
| press_stapler | 58 | 68 | +10 | 18 | 28 | +10 |
| put_bottles_dustbin | 80 | 79 | -1 | 50 | 28 | -22 |
| put_object_cabinet | 53 | 52 | -1 | 2 | 2 | 0 |
| rotate_qrcode | 91 | 84 | -7 | 1 | 1 | 0 |
| scan_object | 86 | 84 | -2 | 24 | 15 | -9 |
| shake_bottle | 100 | 100 | 0 | 82 | 73 | -9 |
| shake_bottle_horizontally | 100 | 100 | 0 | 82 | 77 | -5 |
| stack_blocks_three | 98 | 100 | +2 | 6 | 5 | -1 |
| stack_blocks_two | 99 | 100 | +1 | 17 | 12 | -5 |
| stack_bowls_three | 70 | 82 | +12 | 26 | 17 | -9 |
| stack_bowls_two | 91 | 94 | +3 | 27 | 25 | -2 |
| stamp_seal | 60 | 59 | -1 | 0 | 0 | 0 |
| turn_switch | 58 | 55 | -3 | 10 | 3 | -7 |

## 实验身份

- imagewam: `/data/user/mask3dimagewam/runs/robotwin-v3-clean-imagewam-30k-8gpu-seed42-20260908-r1/checkpoints/weights/step_030000.pt`
- effectwam: `/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909/geoeffect-30k-8gpu-seed42-r1/checkpoints/weights/step_030000.pt`

精确逐任务原始路径见 `source_index.json`；同目录 `per_task.csv` 可用于制表。
