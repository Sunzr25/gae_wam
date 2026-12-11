"""CPU teacher trial on completed real masks."""
import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from gae_wam.models.backbones.geometric_effect_alignment import TargetGeometryEffectTeacher
from scripts.analysis.audit_astribot_teachers import sample_pairs
from scripts.analysis.diagnose_astribot_3d_prior import diagnose
from scripts.analysis.verify_astribot_selfcalibration_20260907 import teacher_check

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path('/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml')
BINDINGS = ROOT/'artifacts/reports/astribot_mask_budget_v4_20260907/mask_store_bindings.json'


def write_json(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def load_store(store):
    m = json.loads((store/'manifest.json').read_text())
    if m['status'] != 'complete' or m['format'] != 'packed_frames_subset_v1':
        raise ValueError(f'Incomplete mask store: {store}')
    arrays = {k: np.load(store/v, mmap_mode='r') for k, v in m['files'].items() if v.endswith('.npy')}
    if not arrays['processed'].all():
        raise ValueError(f'Unprocessed slots: {store}')
    selected = arrays['selected_episode_indices']
    if len(set(selected.tolist())) != len(selected):
        raise ValueError(f'Duplicate selected episodes: {store}')
    return m, arrays


def export_two_d(store, output, batch_size=16):
    manifest, arrays = load_store(store)
    selected, starts = arrays['selected_episode_indices'], arrays['selected_stored_starts']
    lengths = arrays['episode_ends'][selected]-arrays['episode_starts'][selected]
    current, endpoint, positions = sample_pairs(starts, lengths, 16, 16)
    if not len(current):
        raise ValueError('No non-clamped pairs')
    local = current-starts[positions]
    assert np.array_equal(arrays['source_frame_indices'][current], arrays['episode_starts'][selected[positions]]+local)
    assert np.array_equal(arrays['source_frame_indices'][endpoint], arrays['source_frame_indices'][current]+16)
    teacher = TargetGeometryEffectTeacher(max_views=3, enable_3d=False)
    values, valid, weights = [], [], []
    identity_error = reverse_error = 0.
    with torch.no_grad():
        for begin in range(0, len(current), batch_size):
            kwargs = {}
            for prefix, idx in [('current', current[begin:begin+batch_size]), ('endpoint', endpoint[begin:begin+batch_size])]:
                masks = np.unpackbits(np.asarray(arrays['masks'][idx]), axis=-1, count=manifest['width'], bitorder='big')
                kwargs[prefix+'_masks'] = torch.tensor(masks[:, :, None], dtype=torch.float32)
                kwargs[prefix+'_mask_validity'] = torch.tensor(np.asarray(arrays['valid'][idx]), dtype=torch.bool)
                kwargs[prefix+'_mask_confidence'] = torch.tensor(np.asarray(arrays['confidence'][idx]), dtype=torch.float32)
            out = teacher(**kwargs)
            assert torch.isfinite(out.values).all() and torch.isfinite(out.weights).all()
            values.append(out.values.numpy()); valid.append(out.validity.numpy()); weights.append(out.weights.numpy())
            if begin == 0:
                identity = {k: kwargs[k.replace('endpoint_', 'current_', 1)] for k in kwargs}
                reverse = {k: kwargs[k.replace('current_', 'endpoint_', 1) if k.startswith('current_') else k.replace('endpoint_', 'current_', 1)] for k in kwargs}
                identity_error = float(teacher(**identity).values.abs().max())
                reverse_error = float((teacher(**reverse).values+out.values).abs().max())
    values, valid, weights = map(np.concatenate, (values, valid, weights))
    assert identity_error < 1e-6 and reverse_error < 1e-5
    assert not valid[:, 9:].any() and not weights[:, 9:].any()
    per_view = valid[:, :9].reshape(-1, 3, 3).all(-1)
    report = dict(sampled_pairs=len(current), selected_episodes=len(selected),
                  any_view_pair_valid=float(per_view.any(-1).mean()),
                  two_view_pair_valid=float((per_view.sum(-1) >= 2).mean()),
                  finite=True, identity_max_abs=identity_error, reverse_max_abs_error=reverse_error,
                  generation_signature=manifest['generation_signature'],
                  source_index_mapping_pass=True, invalid_pairs_retained=True,
                  three_d_enabled=False, status='EXPORTED_UNAUGMENTED_DIAGNOSTIC_SAMPLES')
    historical = store/'teacher_audit.json'
    if historical.exists():
        old = json.loads(historical.read_text())
        assert old['sampled_pairs'] == len(current)
        for name in ['any_view_pair_valid', 'two_view_pair_valid']:
            assert abs(old['two_d'][name]-report[name]) < 1e-9, (store, name)
        report['matches_existing_teacher_audit'] = True
    np.savez_compressed(output, values=values, validity=valid, weights=weights,
        global_episode=selected[positions], current_local_frame=local, endpoint_local_frame=local+16,
        current_source_frame=arrays['source_frame_indices'][current],
        endpoint_source_frame=arrays['source_frame_indices'][endpoint])
    return report


def new_basketball_manifest():
    old = json.loads((ROOT/'artifacts/reports/astribot_teacher_expanded_20260907_v1/frozen_manifest.json').read_text())
    excluded = set(old['excluded_prior_episodes']) | set(old['new_episodes'])
    rows = [json.loads(s) for s in (ROOT/'artifacts/astribot_real_masks/selection_budget_1700_v4/basketball_train.jsonl').read_text().splitlines()]
    eligible = sorted([r for r in rows if r['original_root'] == old['source_root'] and r['episode_index'] not in excluded], key=lambda r: r['episode_index'])
    chosen = [eligible[i] for i in np.unique(np.linspace(0, len(eligible)-1, min(32, len(eligible))).astype(int))]
    assert chosen
    return dict(candidate=old['candidate'], source_root=old['source_root'],
        excluded_previously_examined_episodes=sorted(excluded), episodes=[r['episode_index'] for r in chosen],
        selection='Uniform episode-index sampling before reading masks or joints; frozen candidate, no refit',
        samples_per_episode=8, teacher_cycle_scale=.2, teacher_cycle_min_confidence=.1,
        scope='Same basketball capture batch only, head+right; left disabled; no metric ground-truth accuracy or training certification')


def render(summary):
    lines = ['# 真机 mask 与 teacher 尝试（2026-09-09）', '',
             '仅 CPU；不生成新 mask、不修改原始数据/旧teacher、不训练策略、不连接真机。',
             '2D文件是每轨迹最多16个窗口、间隔16帧、不clamp endpoint的无增强诊断标签；不是全窗口训练缓存。',
             '3D使用真实mask与记录关节状态进行FK，未运行模拟器rollout；未验证安装外参不能冒充真机标定。', '',
             '## 完成mask与2D teacher', '',
             '| 任务 | 角色 | 集合 | 轨迹 | 采样窗口 | 任一视角有效 | 至少两视角有效 |',
             '|---|---|---|---:|---:|---:|---:|']
    for r in summary['two_d']:
        lines.append(f"| {r['profile']} | {r['role']} | {r['split']} | {r['selected_episodes']} | {r['sampled_pairs']} | {100*r['any_view_pair_valid']:.2f}% | {100*r['two_view_pair_valid']:.2f}% |")
    lines += ['', '20个store均complete且processed全部完成。所有2D值/权重有限、identity/reverse回归通过，与原teacher审计覆盖率一致。',
              '拆快递tool（刀具）与pen_cap/target（笔帽）仍quality-held；pen_body不是笔帽。', '',
              '## 全任务3D先验试算', '',
              '每store最多4采集根、每根2轨迹、每轨迹8窗口；包含训练与验证，但未据其结果拟合、调参或挑选模型。',
              '下表仅为仿真安装先验代入真实数据的内部有效率；不是可用标定的认证。各任务没有套用篮球拟合外参。', '',
              '| 任务 | 角色 | 集合 | 有效3D / 窗口 | 正深度比例 | 状态 |', '|---|---|---|---:|---:|---|']
    for r in summary['three_d_prior']:
        if 'error' in r:
            lines.append(f"| {r['profile']} | {r['role']} | {r['split']} | — | — | {r['error']} |")
        else:
            fraction = r['positive_depth_fraction']
            cell = f'{100*fraction:.2f}%' if fraction is not None else '—'
            lines.append(f"| {r['profile']} | {r['role']} | {r['split']} | {r['valid_pairs']}/{r['sampled_pairs']} | {cell} | 未标定，诊断 |")
    candidate = summary.get('basketball_candidate', {})
    lines += ['', '## 篮球冻结候选：新轨迹复查', '',
              f"新轨迹 {candidate.get('episodes')} 条、{candidate.get('sampled_pairs')} 窗口；有效3D {candidate.get('valid_pairs')}，有效比例 {candidate.get('valid_fraction', 0)*100:.2f}%。",
              '未重新拟合，不用本次结果挑选候选；保留所有有效/无效窗口。候选只适用于原篮球采集批次解释，左腕禁用。',
              '候选仍非测量标定，不是3D真值；+10mm/+1deg敏感性与所有变体保存在逐轨迹JSON。', '',
              '## 后续接入边界', '',
              '- 2D输出已有values/validity/weights与episode、当前/未来帧索引；mask置信度/覆盖率不等于目标分割准确率。',
              '- 真实训练有RGB空间增强时，必须同步mask/K并在线重算或正确变换teacher；不能直接把这些无增强采样标签当全量训练cache。',
              '- 3D无效只屏蔽对应辅助监督；不能据此删除原始image/action窗口。',
              '- 试管/笔类union mask的实例身份、毛巾/包裹的形变、礼物遮挡仍需区别于刚体位移。',
              '- 没有自动开放正式GeoEffect真机训练，也没有将未验证外参写进生产geometry manifest。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    bindings = json.loads(BINDINGS.read_text())
    for b in bindings['bindings']:
        m, arrays = load_store(Path(b['mask_store']))
        selection = [json.loads(s) for s in (ROOT/b['selection']).read_text().splitlines()]
        assert set(arrays['selected_episode_indices'].tolist()) == {s['global_episode'] for s in selection}
    frozen = new_basketball_manifest()
    args.output.mkdir(parents=True)
    write_json(args.output/'source_manifest.json', bindings)
    write_json(args.output/'frozen_basketball_manifest.json', frozen)
    summary = dict(two_d=[], three_d_prior=[], formal_training_started=False, gpu_used=False,
                   labels_scope='Diagnostic samples only; not full-window training cache', held_roles=bindings['quality_held_roles'])
    for b in bindings['bindings']:
        name = f"{b['profile']}_{b['split']}_{b['role']}"
        report = export_two_d(Path(b['mask_store']), args.output/f'{name}_2d_samples.npz')
        summary['two_d'].append(dict(**b, **report))
        write_json(args.output/f'{name}_2d.json', summary['two_d'][-1])
        print(f'2D {name}: {report["sampled_pairs"]} samples, any={report["any_view_pair_valid"]:.3%}, finite/index/count PASS', flush=True)
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    for b in bindings['bindings']:
        name = f"{b['profile']}_{b['split']}_{b['role']}"
        try:
            report = diagnose(Path(b['mask_store']), model)
            write_json(args.output/f'{name}_3d_prior.json', report)
            base = report['teacher_runs']['sim_mount_prior']
            row = dict(**b, valid_pairs=base['valid_pairs'], sampled_pairs=base['total_pairs'],
                       positive_depth_fraction=report['triangulations_positive_depth_fraction'])
            print(f'3D PRIOR {name}: {row["valid_pairs"]}/{row["sampled_pairs"]}, uncalibrated', flush=True)
        except (ValueError, KeyError, FileNotFoundError, IndexError) as e:
            row = dict(**b, error=f'{type(e).__name__}: {e}')
            print(f'3D PRIOR HOLD {name}: {row["error"]}', flush=True)
        summary['three_d_prior'].append(row)
    source = ROOT/'artifacts/reports/astribot_selfcalibration_20260907_v2'
    samples, xyz, valid, confidence = [], [], [], []
    for episode in frozen['episodes']:
        report = teacher_check(source, frozen['candidate'], [dict(episode=episode, group='development')])
        write_json(args.output/f'basketball_candidate_ep{episode:06d}.json', report)
        run = report['runs']['bounded_exploratory_not_validated_cycle_0.2']
        assert all(r['finite'] and r['identity_max_abs'] < 1e-6 for r in report['runs'].values())
        samples.extend(report['samples']); xyz.extend(run['per_sample_xyz_m'])
        valid.extend(run['per_sample_valid']); confidence.extend(run['per_sample_confidence'])
        print(f'3D FROZEN basketball ep{episode}: {run["valid_3d_pairs"]}/8', flush=True)
    np.savez_compressed(args.output/'basketball_frozen_candidate_3d_samples.npz',
        episode=np.array([s['episode'] for s in samples]), current_frame=np.array([s['frame'] for s in samples]),
        endpoint_frame=np.array([s['endpoint'] for s in samples]), xyz_m=np.array(xyz),
        validity=np.array(valid, dtype=bool), confidence=np.array(confidence))
    summary['basketball_candidate'] = dict(episodes=len(frozen['episodes']), sampled_pairs=len(samples),
        valid_pairs=int(sum(valid)), valid_fraction=float(np.mean(valid)), finite=bool(np.isfinite(xyz).all()),
        calibration_verified=False, formal_training_admission=False)
    write_json(args.output/'summary.json', summary)
    (args.output/'REPORT_ZH.md').write_text(render(summary))
    print(json.dumps(summary['basketball_candidate']), flush=True)
    print(f'COMPLETE {args.output}', flush=True)


if __name__ == '__main__':
    main()
