"""Offline, publication-format ablation analysis. No model or simulator imports.

Reuse frozen, previously audited rollout tables; preserve their historical
protocol limitations. New output only. Main analysis fixes evaluation seeds
42/43 and final checkpoints trained with seed 42.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/reports'
PARENT = BASE / 'geoeffect_grounding_paired_20260907/B_paired_statistics'
GO = [BASE / f'grounding_only_seed{s}_complete_202609{d}' for s, d in [(42, '10'), (43, '11')]]
AUDIT = ROOT / 'artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3'
ROBO = BASE / 'robotwin_result_diagnosis_20260915_r1'
CONTROLS = ['Grounding-only', '2D-only', 'DirectAlign']
COLORS = {'Grounding-only': '#0072B2', '2D-only': '#D55E00', 'DirectAlign': '#009E73'}
MARKERS = {'Grounding-only': 'o', '2D-only': 's', 'DirectAlign': '^'}
AXES = {'Background Textures': 1076, 'Camera Viewpoints': 1599,
        'Language Instructions': 1537, 'Light Conditions': 1142,
        'Objects Layout': 1525, 'Robot Initial States': 1550, 'Sensor Noise': 1601}
SHORT = {'Background Textures': 'Background', 'Camera Viewpoints': 'Camera',
         'Language Instructions': 'Language', 'Light Conditions': 'Lighting',
         'Objects Layout': 'Object layout', 'Robot Initial States': 'Robot init.',
         'Sensor Noise': 'Sensor noise', 'overall': 'Overall', 'other_six': 'Other six axes'}
EXPECTED = {'LIBERO-Plus': {42: [8152, 8064, 8065, 8100], 43: [8156, 8118, 8107, 8127]},
            'LIBERO': {42: [982, 980, 983, 972], 43: [976, 984, 970, 982]}}
BOOTSTRAP_SEED = 20260907
SELECTION_SEED = 20260913
LIMITATION = ('Log-matched exploratory analysis, conditional on a shared historical protocol. '
              'Historical simulator binaries, complete evaluator snapshots and unlogged retries '
              'are not fully verified. Fixed checkpoints; no independent training-seed variance estimate.')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def canonical_key(row):
    return tuple(row[k] for k in ['benchmark', 'suite', 'original_task_id', 'config_id', 'evaluation_seed', 'trial'])


def unique(rows):
    result = {}
    for row in rows:
        key = canonical_key(row)
        if key in result:
            raise ValueError(f'Duplicate canonical key: {key}')
        result[key] = row
    return result


def validate_common(arms):
    reference = next(iter(arms.values()))
    for control, arm in arms.items():
        if arm.keys() != reference.keys():
            raise ValueError(f'Missing canonical keys: {control}')
        for key, row in arm.items():
            for field in ['M', 'initial_state_fingerprint', 'instruction', 'perturbation', 'config_name']:
                if row[field] != reference[key][field]:
                    raise ValueError(f'Common full-method record differs: {control}/{key}/{field}')


def load_pairs():
    groups = {c: [] for c in CONTROLS}
    files = [(PARENT / 'paired_rollouts.csv', None)] + [(d / 'paired_rollouts.csv', 'Grounding-only') for d in GO]
    for path, forced in files:
        for row in read_csv(path):
            control = forced or row['comparison'].split(' - ')[1]
            row['benchmark'] = {'standard': 'LIBERO', 'plus': 'LIBERO-Plus'}.get(row['benchmark'], row['benchmark'])
            for k in ['original_task_id', 'config_id', 'evaluation_seed', 'trial', 'M', 'C']:
                row[k] = int(row[k])
            if row['evaluation_seed'] not in (42, 43) or row['M'] not in (0, 1) or row['C'] not in (0, 1):
                raise ValueError('Unexpected evaluation seed or outcome')
            row['control'] = control
            row['analysis_source'] = str(path)
            groups[control].append(row)
    arms = {c: unique(rows) for c, rows in groups.items()}
    validate_common(arms)
    manifests = [PARENT / 'source_manifest.json'] + [d / 'source_manifest.json' for d in GO]
    identities = defaultdict(set)
    sources = []
    for path in manifests:
        data = read_json(path)
        for src in data['sources']:
            if src['method'] not in CONTROLS + ['2D+3D']:
                continue
            if src['training_seed'] != 42 or src['checkpoint_step'] != 34720:
                raise ValueError('Training seed or fixed-checkpoint mismatch')
            fp = src.get('recorded_checkpoint_fingerprint', src.get('checkpoint_fingerprint'))
            if not fp:
                raise ValueError('Missing archived checkpoint identity')
            identities[src['method']].add((str(Path(src['checkpoint']).resolve()), fp))
        sources.append(dict(path=str(path), manifest=data))
    if any(len(v) != 1 for v in identities.values()) or set(identities) != set(CONTROLS + ['2D+3D']):
        raise ValueError('Checkpoint identity differs across source sets')
    for c, rows in groups.items():
        for benchmark, seeds in EXPECTED.items():
            for seed, counts in seeds.items():
                subset = [r for r in rows if r['benchmark'] == benchmark and r['evaluation_seed'] == seed]
                expected_n = 10030 if benchmark == 'LIBERO-Plus' else 1000
                if (len(subset), sum(r['M'] for r in subset), sum(r['C'] for r in subset)) != (
                        expected_n, counts[0], counts[CONTROLS.index(c) + 1]):
                    raise ValueError(f'Marginal regression failed: {c}/{benchmark}/{seed}')
                if len({(r['suite'], r['original_task_id']) for r in subset}) != 40:
                    raise ValueError('Expected 40 original task clusters')
                if benchmark == 'LIBERO-Plus' and Counter(r['perturbation'] for r in subset) != AXES:
                    raise ValueError('Axis denominators mismatch')
    return groups, dict(sources=sources, reused_archived_checkpoint_identities={k: list(v) for k, v in identities.items()},
                        limitation=LIMITATION, analysis_csvs=[str(p) for p, _ in files])


def bootstrap_weights(clusters, samples=20000, seed=BOOTSTRAP_SEED):
    """One shared draw per original task, reused across axes and evaluation seeds."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((samples, len(clusters)), dtype=np.int16)
    for suite in sorted({c[0] for c in clusters}):
        columns = [i for i, c in enumerate(clusters) if c[0] == suite]
        draws = rng.integers(0, len(columns), size=(samples, len(columns)))
        for local, column in enumerate(columns):
            weights[:, column] = (draws == local).sum(axis=1)
    return weights


def vectors(rows, clusters):
    indices = {c: i for i, c in enumerate(clusters)}
    values = np.zeros((len(clusters), 2), dtype=np.float64)
    for row in rows:
        i = indices[(row['suite'], row['original_task_id'])]
        values[i, 0] += row['M'] - row['C']
        values[i, 1] += 1
    return values


def bootstrap_delta(rows, clusters, weights):
    values = vectors(rows, clusters)
    sums = weights @ values
    if np.any(sums[:, 1] <= 0):
        raise ValueError('Empty bootstrap denominator')
    return 100 * sums[:, 0] / sums[:, 1]


def summarize(rows, clusters, weights):
    if not rows:
        raise ValueError('Empty comparison')
    counts = Counter((r['M'], r['C']) for r in rows)
    n11, n10, n01, n00 = [counts[v] for v in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    boot = bootstrap_delta(rows, clusters, weights)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(N=len(rows), M_success=n11+n10, C_success=n11+n01,
                n11=n11, n10=n10, n01=n01, n00=n00, delta_pp=100*(n10-n01)/len(rows),
                ci_low_pp=float(lo), ci_high_pp=float(hi),
                clusters=len({(r['suite'], r['original_task_id']) for r in rows}),
                exact_mcnemar_p=float(binomtest(n10, n10+n01).pvalue) if n10+n01 else 1.,
                holm_p=None, holm_family='')


def camera_interaction(rows, clusters, weights):
    camera = [r for r in rows if r['perturbation'] == 'Camera Viewpoints']
    other = [r for r in rows if r['perturbation'] != 'Camera Viewpoints']
    a = summarize(camera, clusters, weights)
    b = summarize(other, clusters, weights)
    # It is essential to reuse the SAME task draws for both sides.
    draws = bootstrap_delta(camera, clusters, weights) - bootstrap_delta(other, clusters, weights)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    blo, bhi = np.percentile(draws, [100*.05/(2*3), 100*(1-.05/(2*3))])
    return dict(camera_delta_pp=a['delta_pp'], other_delta_pp=b['delta_pp'],
                interaction_pp=a['delta_pp']-b['delta_pp'], ci_low_pp=float(lo), ci_high_pp=float(hi),
                bonferroni_3_low_pp=float(blo), bonferroni_3_high_pp=float(bhi),
                N_camera=len(camera), N_other=len(other), clusters=len(clusters))


def holm(ps):
    out = np.zeros(len(ps)); previous = 0.
    for i, j in enumerate(np.argsort(ps)):
        previous = max(previous, min(1., ps[j]*(len(ps)-i)))
        out[j] = previous
    return out.tolist()


def analyze(groups, samples):
    stats, interactions, per_task = [], [], []
    for control, all_rows in groups.items():
        for benchmark in EXPECTED:
            both = [r for r in all_rows if r['benchmark'] == benchmark]
            clusters = sorted({(r['suite'], r['original_task_id']) for r in both})
            weights = bootstrap_weights(clusters, samples)
            for seed in ['42', '43', '42+43']:
                rows = [r for r in both if seed == '42+43' or str(r['evaluation_seed']) == seed]
                scopes = {'overall': rows}
                if benchmark == 'LIBERO-Plus':
                    scopes.update({a: [r for r in rows if r['perturbation'] == a] for a in AXES})
                    scopes['other_six'] = [r for r in rows if r['perturbation'] != 'Camera Viewpoints']
                    interactions.append(dict(control=control, evaluation_seeds=seed,
                                             **camera_interaction(rows, clusters, weights)))
                for scope, subset in scopes.items():
                    stats.append(dict(benchmark=benchmark, control=control, evaluation_seeds=seed,
                                      scope=scope, **summarize(subset, clusters, weights)))
                    if seed == '42+43':
                        for suite, task in clusters:
                            rr = [r for r in subset if (r['suite'], r['original_task_id']) == (suite, task)]
                            if not rr:
                                continue
                            ct = Counter((r['M'], r['C']) for r in rr)
                            per_task.append(dict(benchmark=benchmark, control=control, scope=scope, suite=suite,
                                original_task_id=task, original_task_name=rr[0]['original_task_name'],
                                N=len(rr), M_success=sum(r['M'] for r in rr), C_success=sum(r['C'] for r in rr),
                                net_success=ct[(1, 0)]-ct[(0, 1)], n10=ct[(1, 0)], n01=ct[(0, 1)],
                                task_delta_pp=100*(ct[(1, 0)]-ct[(0, 1)])/len(rr)))
    for name, scopes in [('overall_3', {'overall'}), ('exploratory_axes_21', set(AXES))]:
        family = [r for r in stats if r['benchmark'] == 'LIBERO-Plus' and r['evaluation_seeds'] == '42+43' and r['scope'] in scopes]
        for row, p in zip(family, holm([r['exact_mcnemar_p'] for r in family])):
            row['holm_p'] = p; row['holm_family'] = name
    return stats, interactions, per_task


def plot_setup(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
        'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .6, 'savefig.facecolor': 'white',
        'figure.facecolor': 'white'})
    return plt


def save_figure(fig, out, name):
    files = []
    for ext in ['pdf', 'svg', 'png']:
        path = out / 'figures' / f'{name}.{ext}'
        fig.savefig(path, dpi=600 if ext == 'png' else 300)
        files.append(str(path.relative_to(out)))
    return files


def plot_figures(out, stats, interactions, per_task):
    plt = plot_setup(out)
    from matplotlib.lines import Line2D
    files = []
    lookup = {(r['control'], r['scope'], r['evaluation_seeds']): r for r in stats if r['benchmark'] == 'LIBERO-Plus'}
    # A double-column figure with confidence intervals, not significance stars.
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2), gridspec_kw={'width_ratios': [1.18, 1]})
    fig.subplots_adjust(left=.15, right=.985, top=.82, bottom=.27, wspace=.6)
    ax = axes[0]
    scopes = ['overall', 'Camera Viewpoints', 'other_six']
    for ci, control in enumerate(CONTROLS):
        for si, scope in enumerate(scopes):
            r = lookup[control, scope, '42+43']; y = si + (ci-1)*.19
            ax.plot([r['ci_low_pp'], r['ci_high_pp']], [y, y], color=COLORS[control], lw=1.25)
            ax.plot(r['delta_pp'], y, MARKERS[control], color=COLORS[control], ms=4)
    ax.set_yticks(range(3), [SHORT[s] for s in scopes]); ax.invert_yaxis()
    ax.set_xlabel('Full method − control (pp)'); ax.set_title('(a) Location of the gain', loc='left', pad=12)
    ax = axes[1]
    for i, control in enumerate(CONTROLS):
        r = next(r for r in interactions if r['control'] == control and r['evaluation_seeds'] == '42+43')
        ax.plot([r['bonferroni_3_low_pp'], r['bonferroni_3_high_pp']], [i, i], color=COLORS[control], alpha=.3, lw=4)
        ax.plot([r['ci_low_pp'], r['ci_high_pp']], [i, i], color=COLORS[control], lw=1.5)
        ax.plot(r['interaction_pp'], i, MARKERS[control], color=COLORS[control], ms=4)
    ax.set_yticks(range(3), CONTROLS); ax.invert_yaxis()
    ax.set_xlabel('Camera Δ − other-six Δ (pp)'); ax.set_title('(b) Viewpoint interaction', loc='left', pad=12)
    ax.set_ylim(2.5, -.5)
    for ax in axes:
        ax.axvline(0, color='#5A5A5A', lw=.8, ls='--', zorder=0)
        ax.grid(axis='x', color='#E8E8E8', lw=.5)
        ax.set_axisbelow(True)
    handles = [Line2D([0], [0], color=COLORS[c], marker=MARKERS[c], lw=1, label=c) for c in CONTROLS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, 1.0), ncol=3, frameon=False)
    fig.text(.5, .065, 'LIBERO-Plus · eval seeds 42/43 · 40 task clusters · fixed training seed 42', ha='center', fontsize=7)
    fig.text(.5, .012, '95% task-cluster CIs; pale intervals in (b): Bonferroni-adjusted for three contrasts.', ha='center', fontsize=7)
    files += save_figure(fig, out, 'mechanism_viewpoint_main'); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.17, right=.985, top=.87, bottom=.22, wspace=.16)
    scopes = ['overall'] + list(AXES)
    lim = max(abs(lookup[c, s, '42+43'][k]) for c in CONTROLS for s in scopes for k in ['ci_low_pp', 'ci_high_pp'])
    for ax, control in zip(axs, CONTROLS):
        for i, scope in enumerate(scopes):
            r = lookup[control, scope, '42+43']
            ax.plot([r['ci_low_pp'], r['ci_high_pp']], [i, i], color=COLORS[control], lw=1.2)
            ax.plot(r['delta_pp'], i, MARKERS[control], color=COLORS[control], ms=4)
        ax.axvline(0, color='.4', lw=.7, ls='--')
        ax.axhline(.5, color='.85', lw=.6)
        ax.set_xlim(-lim*1.1, lim*1.1); ax.set_ylim(len(scopes)-.5, -.7)
        ax.set_title(f'Full − {control}', fontsize=8.4); ax.grid(axis='x', color='.92', lw=.5)
        ax.set_xlabel('Success-rate difference (pp)')
    axs[0].set_yticks(range(len(scopes)), [SHORT[s] for s in scopes])
    fig.text(.5, .055, 'All seven axes retained · eval seeds 42/43 · pointwise 95% original-task CIs', ha='center', fontsize=7)
    files += save_figure(fig, out, 'supp_all_seven_axes'); plt.close(fig)

    tasks = sorted({(r['suite'], r['original_task_id']) for r in per_task if r['benchmark'] == 'LIBERO-Plus'})
    pltask = {(r['control'], r['scope'], r['suite'], r['original_task_id']): r for r in per_task if r['benchmark'] == 'LIBERO-Plus'}
    matrices = [np.array([[pltask[c, scope, suite, task]['task_delta_pp'] for c in CONTROLS] for suite, task in tasks])
                for scope in ['overall', 'Camera Viewpoints', 'other_six']]
    vmax = max(float(np.max(np.abs(a))) for a in matrices)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 7.6), sharey=True)
    fig.subplots_adjust(left=.15, right=.93, top=.91, bottom=.17, wspace=.15)
    for ax, mat, title in zip(axs, matrices, ['Overall', 'Camera', 'Other six axes']):
        im = ax.imshow(mat, cmap='BrBG', vmin=-vmax, vmax=vmax, aspect='auto', interpolation='nearest')
        for i in range(40):
            for j in range(3):
                ax.text(j, i, f'{mat[i,j]:+.1f}', ha='center', va='center', fontsize=7.2,
                        color='white' if abs(mat[i,j]) > vmax*.62 else '#222222')
        for y in [9.5, 19.5, 29.5]: ax.axhline(y, color='white', lw=1.8)
        ax.set_title(title); ax.set_xticks(range(3), ['Grounding-only', '2D-only', 'DirectAlign'], rotation=30, ha='right', fontsize=7)
    aliases = {'libero_10': 'Long', 'libero_goal': 'Goal', 'libero_object': 'Object', 'libero_spatial': 'Spatial'}
    axs[0].set_yticks(range(40), [f'{aliases[s]} {t:02d}' for s, t in tasks], fontsize=7.2)
    cax = fig.add_axes([.21, .047, .61, .015])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.set_label('Within-task full − control success rate (pp)', fontsize=7)
    fig.suptitle('Task heterogeneity: all 40 original tasks, fixed canonical ordering', fontsize=9, y=.97)
    files += save_figure(fig, out, 'supp_per_task_heterogeneity'); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=.17, right=.98, top=.85, bottom=.25, wspace=.16)
    for ax, control in zip(axs, CONTROLS):
        for i, scope in enumerate(['overall', 'Camera Viewpoints', 'other_six']):
            for seed, off, marker, color in [('42', -.12, 'o', '#0072B2'), ('43', .12, 's', '#D55E00')]:
                r = lookup[control, scope, seed]
                ax.plot([r['ci_low_pp'], r['ci_high_pp']], [i+off]*2, color=color, lw=1)
                ax.plot(r['delta_pp'], i+off, marker, color=color, ms=3.7)
        ax.axvline(0, color='.4', ls='--', lw=.7); ax.set_ylim(2.6, -.6)
        ax.set_title(f'Full − {control}', fontsize=8.4); ax.set_xlabel('Difference (pp)'); ax.grid(axis='x', color='.92', lw=.5)
    axs[0].set_yticks(range(3), ['Overall', 'Camera', 'Other six axes'])
    fig.legend(handles=[Line2D([0],[0], color=c, marker=m, label=f'Eval seed {s}') for s,m,c in [('42','o','#0072B2'),('43','s','#D55E00')]],
               loc='lower center', bbox_to_anchor=(.53, .005), ncol=2, frameon=False)
    files += save_figure(fig, out, 'supp_evaluation_seed_sensitivity'); plt.close(fig)
    return files


def prepare_view_probe(out):
    index = read_json(AUDIT / 'replay_index.json')
    by_identity = defaultdict(dict)
    for r in index['records']:
        key = r['identity']['identity_id']
        if r['arm'] in by_identity[key]: raise ValueError('Duplicate fixed-state arm')
        by_identity[key][r['arm']] = r
    selected = []
    for key, arms in sorted(by_identity.items()):
        r = arms.get('geoeffect'); other = arms.get('imagewam')
        if r is None or other is None or r['identity'] != other['identity']:
            raise ValueError('Fixed-state identity mismatch')
        ident = r['identity']
        if ident['phase'] not in ['contact_onset', 'active_manipulation'] or ident['phase_slot'] != 1:
            continue
        files = {}; snapshots = []
        for method in arms:
            directory = AUDIT / 'runs' / method / key
            files[method] = sorted(p.name for p in directory.iterdir() if p.is_file())
            snapshots += [str(directory / f) for f in files[method]
                          if any(x in f.lower() for x in ['snapshot', 'sim_state', 'qpos', 'qvel'])]
        selected.append(dict(identity=ident, source_index=str(AUDIT / 'replay_index.json'),
                             source_records={m: str(AUDIT / 'runs' / m / key / 'record.json') for m in arms},
                             saved_files=files, saved_snapshot_candidates=snapshots,
                             direct_snapshot_restore_ready=bool(snapshots)))
    # Historical phase names are not silently substituted.
    if len(selected) != 80 or len({(r['identity']['base_suite'], r['identity']['base_task_index']) for r in selected}) != 40:
        raise ValueError(f'Expected 80 states/40 tasks, got {len(selected)}')
    plan = dict(status='PREPARED_NOT_EXECUTED', selection_seed=SELECTION_SEED,
        selection_rule='All 40 original tasks; contact_onset and active_manipulation; existing phase_slot=1; canonical ID order; no outcome or model output filter; no random draw needed.',
        methods=['ImageWAM', '2D+3D', 'Grounding-only', '2D-only'], training_seed=42, checkpoint_step=34720,
        action_horizon=16, executed_prefix=12, num_inference_steps=10,
        views_per_state=3, camera_settings='UNRESOLVED: select verified official camera perturbations before rendering',
        action_chunk_queries=960, new_policy_rollouts=0, pilot_states=8,
        note='Restoring states from demonstrations would require separate model-free preparation steps; these are NOT included in the 960 action-query count.',
        pilot_identity_ids=[r['identity']['identity_id'] for r in selected[:8]],
        resource_status='No new task-specific GPU allocation confirmed; NVIDIA visibility alone is not allocation.',
        inference_seed_rule='Use formal evaluator seed rule; matched noise across views, independent reset across methods. No new inference has run.',
        required_controls=['target visibility/occlusion audit', 'nominal action quality', 'non-collapsed state/task response',
                           'translation and rotation reported separately after verified controller scaling', 'gripper flip fraction'],
        states=selected)
    write_json(out / 'view_probe' / 'locked_states.json', plan)
    (out / 'view_probe' / 'README.md').write_text(
        '# 固定状态视角干预：准备状态，不是实验结果\n\n'
        '已按共同示范元数据锁定80状态（40任务×contact onset/active manipulation各1），未按输赢或模型输出筛选。'
        '原始索引保存了状态恢复成功的诊断值，但这些值不是完整状态文件。\n\n'
        f'选定状态中找到独立 snapshot 文件的数量：{sum(r["direct_snapshot_restore_ready"] for r in selected)}。'
        'geometry.npz 是内外参等相机信息，action_chunk.npy 是模型预测块，均不能冒充完整 simulator snapshot。'
        '可复用 scripts/analysis/run_future_action_targeted_replay.py 的 demo-frame 恢复逻辑，但不能直接运行该脚本：'
        '它还会做未来图像生成、动作执行和重复核对，不符合本 probe 的范围。\n\n'
        '需要先补齐：当前版本的共同状态恢复、官方相机位姿配置、四模型正式 action-only 调用接口与明确GPU分配。'
        '不能靠旧12次 Figure3 补录预算或可见GPU自动开跑。'
        '实际动作量需核实controller标度后再标米/弧度，网络输出不能直接当物理位移。\n\n'
        '先8状态做技术验证（计入80），正确后才扩展。无新结果，不生成空白占位机制图或模拟数据图。\n')
    return dict(locked_states=len(selected), original_tasks=40,
                directly_archived_snapshots=sum(r['direct_snapshot_restore_ready'] for r in selected),
                executed_queries=0, planned_queries=960, gpu_allocation_confirmed=False)


def teacher_context(out):
    # Frozen report only: do not chase changing live evaluation logs.
    report = read_json(ROBO / 'analysis.json')
    rows = read_csv(ROBO / 'per_task.csv')
    if len(rows) != 50 or len({r['task'] for r in rows}) != 50:
        raise ValueError('Teacher context requires all 50 tasks')
    if sum(int(r['clean_net']) for r in rows) != 77:
        raise ValueError('Clean task totals changed')
    for row in rows:
        for k in ['teacher_2d_fraction', 'teacher_3d_fraction']:
            row[k] = float(row[k])
        row['clean_net'] = int(row['clean_net'])
    write_csv(out / 'tables' / 'robotwin_teacher_clean_context.csv', rows)
    plt = plot_setup(out)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.1), sharey=True)
    fig.subplots_adjust(left=.1, right=.98, top=.82, bottom=.21, wspace=.18)
    group_style = {'movable_target': ('#0072B2', 'o', 'Movable target'),
                   'static_contact': ('#D55E00', 's', 'Static contact'),
                   'fixed_base_articulated': ('#009E73', '^', 'Articulated')}
    rho = {}
    for ax, dimension in zip(axs, ['2d', '3d']):
        for group, (color, marker, label) in group_style.items():
            subset = [r for r in rows if r['group'] == group]
            ax.scatter([100*r[f'teacher_{dimension}_fraction'] for r in subset], [r['clean_net'] for r in subset],
                       color=color, marker=marker, s=18, linewidths=.35, edgecolors='white', alpha=.85, label=label)
        value = spearmanr([r[f'teacher_{dimension}_fraction'] for r in rows], [r['clean_net'] for r in rows]).statistic
        rho[dimension] = float(value)
        ax.axhline(0, color='.5', lw=.7, ls='--'); ax.set_xlim(0, 102)
        ax.set_xlabel(f'Usable {dimension.upper()} teacher windows (%)')
        ax.set_title(f'{dimension.upper()} availability; Spearman ρ = {value:+.2f}', fontsize=8.5)
    axs[0].set_ylabel('Clean: EffectWAM − ImageWAM (pp)')
    axs[1].legend(frameon=False, fontsize=7, loc='best')
    fig.text(.5, .04, '50 tasks × 100 trials/method · teacher availability ≠ teacher accuracy', ha='center', fontsize=7)
    files = save_figure(fig, out, 'supp_teacher_availability_context'); plt.close(fig)
    result = dict(source_report=str(ROBO / 'analysis.json'), source_csv=str(ROBO / 'per_task.csv'),
        captured_utc=report['captured_utc'], sampled_windows=report['teacher']['overall']['sampled_windows'],
        spearman_descriptive_only=rho, N_tasks=50,
        limitations=['Uses complete CLEAN task rates only; unfinished Random results are not used in this figure.',
                     'Availability is not displacement accuracy or actual augmented training-step yield.',
                     'Observational cross-task correlation, not a causal mechanism test.',
                     'Single training seed; existing target-physics categories are exploratory.'])
    write_json(out / 'tables' / 'teacher_context.json', result)
    return files, result


def reports(out, stats, interactions, per_task, source, probe, teacher, samples):
    chosen = [r for r in interactions if r['evaluation_seeds'] == '42+43']
    lines = ['# EffectWAM 机制分析：离线论文图第一批', '',
        '本批完成组件分解、相机交互、任务异质性、evaluation-seed敏感性与teacher可用性背景图。'
        '它们定位效应，不构成视觉—动作因果机制已经得到证明。', '',
        '## 新的直接交互检验', '',
        '差值方向都是完整方法减控制方法；interaction=相机轴差值−其他六轴合并差值。'
        '两项使用相同原始task bootstrap抽样，保留协方差，不能由两个独立CI相减。', '',
        '| 控制方法 | 相机 Δ pp | 其他六轴 Δ pp | Interaction pp | 95% CI | 三比较 Bonferroni 区间 |',
        '|---|---:|---:|---:|---|---|']
    for r in chosen:
        lines.append(f"| {r['control']} | {r['camera_delta_pp']:+.3f} | {r['other_delta_pp']:+.3f} | {r['interaction_pp']:+.3f} | [{r['ci_low_pp']:+.3f}, {r['ci_high_pp']:+.3f}] | [{r['bonferroni_3_low_pp']:+.3f}, {r['bonferroni_3_high_pp']:+.3f}] |")
    lines += ['', '三项点估计都支持收益更集中于相机轴；三比较校正后，Grounding-only和DirectAlign区间跨零，'
              '2D-only的下界也接近零。不能把三项都写成强而稳定的机制证据。']
    lines += ['', '## 任务贡献与限制', '']
    for c in CONTROLS:
        for scope in ['overall', 'Camera Viewpoints']:
            rr = [r for r in per_task if r['benchmark'] == 'LIBERO-Plus' and r['control'] == c and r['scope'] == scope]
            signs = Counter('正' if r['net_success'] > 0 else '负' if r['net_success'] < 0 else '平' for r in rr)
            positive = sum(max(0, r['net_success']) for r in rr)
            top5 = sum(sorted([max(0, r['net_success']) for r in rr], reverse=True)[:5])
            lines.append(f'- 完整方法−{c} / {scope}：正{signs["正"]}、负{signs["负"]}、平{signs["平"]}；前5个正贡献任务占所有正贡献 {100*top5/positive:.1f}%。分母不是净提升，所有负向任务保留。')
    lines += ['', f'- CI：suite分层、40个original task、{samples:,}次bootstrap，bootstrap_seed={BOOTSTRAP_SEED}。两eval seed共享同一task cluster。',
        '- 主图使用pointwise 95% CI；interaction附98.333% percentile区间，作为三项Bonferroni调整的近似bootstrap区间。不声称精确同时覆盖。',
        '- exact McNemar仅作为表格补充，不处理task内相关性；本次overall三比较Holm一族，七轴21比较另一族，与旧两比较报告的Holm family不同，旧报告未修改。',
        '- 相机与其他轴比较仍有扰动难度/组成差异；不是固定物理状态的相机干预。没有因果归因，也没有独立training-seed方差估计。',
        '- 历史日志身份和已存协议核对通过，但历史simulator二进制、完整源码与未记录重试不能完全追溯。沿用log-matched条件性解释。',
        '- 所有图固定train seed42/final34720，eval42/43；不混seed44，不以新结果改权重。',
        '- teacher背景图只用RoboTwin完整clean50任务；可用率不是精度，相关性不能证明teacher导致收益或退化。', '',
        '## 尚未执行的机制实验', '',
        f'- 已锁定80状态，但可直接恢复的独立snapshot文件为{probe["directly_archived_snapshots"]}。详见view_probe/README.md。',
        '- 960次action-chunk查询尚未执行；没有本轮明确GPU分配。没有新渲染、模型推理、回放或rollout。',
        '- “共同变对 vs 共同接近”需要四消融在共同状态/有效teacher支持上的新诊断tensor；现有320-state只有两个方法，不能补猜其余方法。',
        '- GT3D是sample-validated仿真复现标签，其与重建质心的语义差别必须先核实；本批不把边际成功率作精度机制证据。FullAlign需另外控制不同head/target/loss尺度，未混作严格单因素。', '',
        '## 投稿使用建议', '',
        '- 主文优先mechanism_viewpoint_main：作为扰动定位/组件分析图，而不是声称已经完成机制因果验证。',
        '- supp_all_seven_axes、supp_per_task_heterogeneity、supp_evaluation_seed_sensitivity放补充材料。',
        '- supp_teacher_availability_context仅作监督覆盖率背景，若版面不足可以只留表格。',
        '- PDF是首选投稿格式，SVG可编辑，PNG为600dpi浏览/排版备份。英文图注见captions_en.md。',
        '- 文件字体为DejaVu Sans，PDF嵌入TrueType，SVG保留文字；主图按双栏7.16英寸设计，最小字号7pt。', '']
    (out / 'report_zh.md').write_text('\n'.join(lines))
    captions = '''# Suggested captions (not causal claims)

## mechanism_viewpoint_main

**Viewpoint-localized differences between the full method and its ablations.**
(a) LIBERO-Plus success-rate differences for all perturbations, camera viewpoints,
and the pooled remaining six axes. (b) The camera difference minus the other-six-axis
difference, computed using the same bootstrap task draws. Dots denote pooled
differences; thin intervals are pointwise 95% percentile intervals from a
suite-stratified bootstrap over 40 original tasks (20,000 draws). Pale intervals
in (b) use 98.333% percentile limits for an approximate Bonferroni adjustment over
three interaction contrasts. Evaluation seeds 42 and 43 reuse each method's fixed
final checkpoint (training seed 42, step 34,720); they do not estimate independent
training-seed variability. All decompositions are post hoc. Rollout identities and
recorded inference settings match, but statistical interpretation is conditional
on a common historical protocol because simulator/evaluator provenance is incomplete.
This is an across-axis analysis, not a controlled camera intervention or a causal
demonstration of visual–action consistency.

## supp_all_seven_axes

**Complete perturbation decomposition.** Full-method minus control differences are
shown for all seven official axes and the overall pooled rate; negative effects are
retained. Error bars are pointwise original-task-cluster 95% intervals, not simultaneous
intervals. Evaluation/checkpoint/provenance qualifications are as in the main figure.

## supp_per_task_heterogeneity

**Heterogeneity across all 40 original LIBERO tasks.** Each cell is the within-task
success-rate difference in percentage points, using both evaluation seeds. Canonical
task order is fixed, not sorted by the effect. A common symmetric color scale is used
across panels. The pooled overall estimand weights tasks by their rollout totals;
cell colors are not unweighted contributions to that pooled statistic. Exact rollout
denominators and net-success contributions are provided in the source table.

## supp_evaluation_seed_sensitivity

**Sensitivity across evaluation seeds at fixed checkpoints.** Each seed is shown
separately with pointwise original-task-cluster 95% intervals. Evaluation seeds are
not independent training replicates.

## supp_teacher_availability_context

**Teacher availability and clean-task performance differences on RoboTwin.** Each
point is one of 50 tasks, with 100 clean evaluation trials per method. Availability
comes from a previously recorded task-balanced audit of 4,096 windows, before
stochastic augmentation and noise weighting; it does not measure geometric accuracy
or actual training-step supervision yield. Spearman coefficients are descriptive
cross-task associations. Colors denote exploratory target-physics categories, not
outcome-defined groups. This plot does not establish that teacher availability causes
performance changes, and does not include the unfinished Random task set.
'''
    (out / 'captions_en.md').write_text(captions.replace('20,000', f'{samples:,}'))
    (out / 'README.md').write_text('# EffectWAM mechanism analysis: paper figure package\n\n'
        'Open [index.html](index.html). Main figure: `figures/mechanism_viewpoint_main.pdf`.\n\n'
        'All figures use existing records only. See [中文报告](report_zh.md), [captions](captions_en.md), '
        '[view probe blockers](view_probe/README.md), and `validation_report.json`.\n\n'
        'CPU reproduction from the repository root:\n\n```bash\n'
        "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\\n"
        '/data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_mechanism_paper_20260915.py \\\n'
        '--output artifacts/mechanism_analysis/reproduce_new --bootstrap-samples 20000\n```\n\n'
        'Outputs refuse overwrite. New output files are readable; source files and ongoing experiments are not modified.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap-samples', type=int, default=20000)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if a.bootstrap_samples < 100: raise ValueError('Need >=100 bootstrap samples; use 20000 for paper')
    out = a.output.resolve(); out.mkdir(parents=True)
    for name in ['figures', 'tables', 'view_probe', 'sources', 'code']:
        (out / name).mkdir()
    groups, source = load_pairs()
    print('PASS: 66,180 paired contrast rows; identities/marginals/checkpoints verified against archived audits', flush=True)
    stats, interactions, tasks = analyze(groups, a.bootstrap_samples)
    write_json(out / 'source_manifest.json', source)
    for name, rows in [('paired_statistics', stats), ('camera_interactions', interactions), ('per_task_contributions', tasks)]:
        write_csv(out / 'tables' / f'{name}.csv', rows)
        write_json(out / 'tables' / f'{name}.json', rows)
    # Self-contained cached inputs for review and provenance; no large checkpoints.
    for i, path in enumerate([PARENT] + GO):
        directory = out / 'sources' / f'{i}_{path.name}'; directory.mkdir()
        for name in ['paired_rollouts.csv', 'source_manifest.json']:
            shutil.copyfile(path / name, directory / name)
    shutil.copyfile(__file__, out / 'code' / Path(__file__).name)
    test_file = ROOT / 'tests/test_mechanism_paper_20260915.py'
    shutil.copyfile(test_file, out / 'code' / test_file.name)
    files = plot_figures(out, stats, interactions, tasks)
    teacher_files, teacher = teacher_context(out); files += teacher_files
    probe = prepare_view_probe(out)
    reports(out, stats, interactions, tasks, source, probe, teacher, a.bootstrap_samples)
    pages = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>EffectWAM mechanism analysis</title>',
        '<style>body{font:16px system-ui;max-width:1050px;margin:30px auto;padding:0 20px;color:#222}img{width:100%;height:auto;border:1px solid #ddd}section{margin:35px 0}a{color:#0072b2}p{line-height:1.5}</style>',
        '<h1>EffectWAM: ablation analysis</h1><p>Existing records only. Fixed training seed 42; LIBERO eval seeds 42/43. '
        'Exploratory, log-matched evidence—not a controlled causal mechanism experiment.</p>',
        '<p><a href="report_zh.md">中文报告</a> · <a href="captions_en.md">Paper captions</a> · '
        '<a href="tables/camera_interactions.csv">Interaction data</a> · <a href="view_probe/README.md">Next-stage blockers</a></p>']
    for png in [f for f in files if f.endswith('.png')]:
        stem = png[:-4]
        pages += [f'<section><h2>{html.escape(Path(stem).name)}</h2><p><a href="{stem}.pdf">PDF</a> · '
                  f'<a href="{stem}.svg">Editable SVG</a> · <a href="{png}">600-dpi PNG</a></p>'
                  f'<a href="{png}"><img src="{png}" alt="{html.escape(Path(stem).name)}"></a></section>']
    pages.append('</html>'); (out / 'index.html').write_text('\n'.join(pages))
    from PIL import Image
    exported = []
    for file in files:
        path = out / file
        if not path.is_file() or path.stat().st_size == 0: raise ValueError(f'Missing figure: {path}')
        record = dict(path=file, bytes=path.stat().st_size)
        if file.endswith('.png'):
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im: record['pixels'] = list(im.size)
        exported.append(record)
    validation = dict(created_utc=datetime.now(timezone.utc).isoformat(), output=str(out),
        bootstrap_samples=a.bootstrap_samples, bootstrap_seed=BOOTSTRAP_SEED, selection_seed=SELECTION_SEED,
        official_axis_denominators_verified=True, all_marginals_verified=True, duplicate_missing_keys=0,
        full_method_records_equal_across_controls=True, original_clusters_combined_seeds=40,
        source_provenance=LIMITATION, exported_figures=exported, view_probe=probe,
        publication_sampling_budget=a.bootstrap_samples == 20000,
        visual_review='PENDING; must open rendered figures before approving layout',
        new_training=0, new_policy_inference=0, new_rendering=0, new_rollouts=0, existing_experiment_modifications=0)
    write_json(out / 'validation_report.json', validation)
    for path in out.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    out.chmod(0o755)
    archive = out.with_suffix('.zip')
    if archive.exists(): raise FileExistsError(archive)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file(): z.write(path, Path(out.name) / path.relative_to(out))
    archive.chmod(0o644)
    print(json.dumps(dict(output=str(out), archive=str(archive), interactions=[r for r in interactions if r['evaluation_seeds']=='42+43'],
                          view_probe=probe), indent=2), flush=True)


if __name__ == '__main__':
    main()
