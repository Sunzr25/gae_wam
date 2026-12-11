"""Episode bookkeeping for NEW HPO recovery packets, without changing policy."""
import difflib
import json
from pathlib import Path
import shutil

POLICY = 'record_unstable_setup_no_retry_no_replacement'


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class PanelProgress:
    def __init__(self, directory, records):
        if records is None:
            raise ValueError('Recovery requires the original fixed scene/instruction panel')
        self.directory = Path(directory)
        self.records = records
        self.valid = {}
        self.errors = {}
        for row in read_rows(self.directory/'episode_end_states.jsonl'):
            self.add_valid(row)
        for row in read_rows(self.directory/'technical_episodes.jsonl'):
            self._add(row, self.errors, technical=True)

    def _add(self, row, target, technical=False):
        i = row['episode_idx']
        if type(i) is not int or not 0 <= i < len(self.records):
            raise ValueError('Episode index outside frozen panel')
        expected = self.records[i]
        if row['seed'] != expected['seed'] or row['instruction'] != expected['instruction']:
            raise ValueError('Scene/instruction drift')
        if self.has(i):
            raise ValueError('Duplicate or conflicting episode outcome')
        if technical:
            if (row.get('success') is not None or row.get('stage') != 'setup_demo'
                    or row.get('exception') != 'UnStableError' or row.get('policy_executed') is not False):
                raise ValueError('Only reviewed pre-policy unstable setup is recoverable')
        elif type(row.get('success')) is not bool:
            raise ValueError('Policy outcome must be a boolean')
        target[i] = row

    def has(self, i):
        return i in self.valid or i in self.errors

    def add_valid(self, row):
        self._add(row, self.valid)

    def unstable(self, i, exc):
        record = self.records[i]
        row = dict(episode_idx=i, seed=record['seed'], instruction=record['instruction'],
                   success=None, stage='setup_demo', exception=type(exc).__name__,
                   message=str(exc), policy_executed=False, automatic_retry=False)
        self._add(row, self.errors, technical=True)
        with (self.directory/'technical_episodes.jsonl').open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        print(f'[technical-episode] index={i} seed={record["seed"]}: {exc}; '
              'not a policy failure; no retry or replacement', flush=True)

    def finish(self, write=True):
        if set(self.valid) | set(self.errors) != set(range(len(self.records))):
            raise ValueError('Unaccounted episodes; refuse a completed summary')
        successes = sum(r['success'] for r in self.valid.values())
        report = dict(planned=len(self.records), valid=len(self.valid),
            technical_missing=len(self.errors), successes=successes,
            valid_only_success_rate=successes/len(self.valid) if self.valid else None,
            full_panel_success_rate=successes/len(self.records) if not self.errors else None,
            missing_episode_indices=sorted(self.errors), panel_accounted=True,
            full_panel_complete=not self.errors, failure_policy=POLICY,
            no_retries=True, no_seed_replacements=True)
        if write:
            write_json(self.directory/'fixed_panel_summary.json', report)
        return report


def patch_packet(packet):
    """Patch the pinned evaluator in a new packet only; leave shared code alone."""
    path = packet/'code/third_party/RoboTwin/script/eval_policy.py'
    original = path.read_text()
    replacements = [
        ('from eval_seed_manifest import load_task_records\n',
         'from eval_seed_manifest import load_task_records\n'
         'from scripts.analysis.robotwin_fixed_panel_progress_20260918 import PanelProgress, POLICY\n'),
        ('"fixed_seed_setup_failure_policy": "fail_closed",',
         '"fixed_seed_setup_failure_policy": POLICY,'),
        ('    clear_cache_freq = args["clear_cache_freq"]\n',
         '    clear_cache_freq = args["clear_cache_freq"]\n'
         '    panel = PanelProgress(Path(args["eval_episode_state_path"]).parent, fixed_seed_records)\n'
         '    TASK_ENV.suc = sum(r["success"] for r in panel.valid.values())\n'
         '    TASK_ENV.test_num = len(panel.valid)\n'),
        ('    while succ_seed < test_num:\n        fixed_record = None\n',
         '    while succ_seed < test_num:\n'
         '        if panel.has(succ_seed):\n'
         '            succ_seed += 1\n'
         '            now_id = succ_seed\n'
         '            continue\n'
         '        fixed_record = None\n'),
        ('        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n        if fixed_record is None:',
         '        try:\n'
         '            TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)\n'
         '        except UnStableError as exc:\n'
         '            panel.unstable(now_id, exc)\n'
         '            TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))\n'
         '            now_id += 1\n'
         '            continue\n'
         '        if fixed_record is None:'),
        ('            episode_idx = TASK_ENV.test_num\n', '            episode_idx = now_id\n'),
        ('        _append_episode_end_state(args.get("eval_episode_state_path"), end_state_record)\n',
         '        panel.add_valid(end_state_record)\n'
         '        _append_episode_end_state(args.get("eval_episode_state_path"), end_state_record)\n'),
        ('    return now_seed, TASK_ENV.suc\n',
         '    panel.finish()\n    return now_seed, TASK_ENV.suc\n'),
        ('    result_suffix = _result_suffix_from_task_config(task_config)\n',
         '    panel_summary = json.loads((save_dir / "fixed_panel_summary.json").read_text())\n'
         '    if not panel_summary["full_panel_complete"]:\n'
         '        print("[panel-accounted-with-missing] " + json.dumps(panel_summary))\n'
         '        return  # Never emit a misleading success/10 legacy result.\n'
         '    result_suffix = _result_suffix_from_task_config(task_config)\n'),
    ]
    updated = original
    for old, new in replacements:
        if updated.count(old) != 1:
            raise ValueError(f'Pinned evaluator patch mismatch: {old[:90]}')
        updated = updated.replace(old, new, 1)
    compile(updated, str(path), 'exec')
    path.write_text(updated)
    helper = packet/'code/scripts/analysis'/Path(__file__).name
    shutil.copyfile(__file__, helper)
    (packet/'fixed_panel_recovery.patch').write_text(''.join(difflib.unified_diff(
        original.splitlines(True), updated.splitlines(True), fromfile='before/eval_policy.py',
        tofile='after/eval_policy.py')))
    base = packet/'code/third_party/RoboTwin/envs/_base_task.py'
    before = base.read_text()
    anchor = ('    def get_cluttered_table(self, cluttered_numbers=10, xlim=[-0.59, 0.59], '
              'ylim=[-0.34, 0.34], zlim=[0.741]):\n')
    if before.count(anchor) != 1:
        raise ValueError('Pinned clutter bounds source changed')
    after = before.replace(anchor, anchor +
        '        # Keep reset-local bounds; never accumulate table offsets in default lists.\n'
        '        xlim, ylim, zlim = list(xlim), list(ylim), list(zlim)\n', 1)
    base.write_text(after)
    (packet/'clutter_reset_bounds.patch').write_text(''.join(difflib.unified_diff(
        before.splitlines(True), after.splitlines(True), fromfile='before/_base_task.py',
        tofile='after/_base_task.py')))
    return dict(failure_policy=POLICY, policy_action_loop_changed=False,
                stability_check_changed=False, seed_panel_changed=False,
                clutter_bounds_reset_local=True,
                affected_random_tasks=['dump_bin_bigbin','put_bottles_dustbin'])
