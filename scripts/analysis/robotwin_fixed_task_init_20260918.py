"""Repair expert-only metadata initialization in NEW fixed-manifest packets."""
import ast
import difflib


PATCHES = {
    'open_laptop': (
        '        super()._init_task_env_(**kwags)\n',
        '        super()._init_task_env_(**kwags)\n'
        '        face_prod = get_face_prod(self.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])\n'
        '        self.arm_tag = ArmTag("left" if face_prod > 0 else "right")\n'),
    'place_object_scale': (
        '        super()._init_task_env_(**kwags)\n',
        '        super()._init_task_env_(**kwags)\n'
        '        self.arm_tag = ArmTag("right" if self.object.get_pose().p[0] > 0 else "left")\n'),
    'put_object_cabinet': (
        '        super()._init_task_env_(**kwags, table_static=False)\n',
        '        super()._init_task_env_(**kwags, table_static=False)\n'
        '        self.arm_tag = ArmTag("right" if self.object.get_pose().p[0] > 0 else "left")\n'
        '        self.origin_z = self.object.get_pose().p[2]\n'),
}


def expert_only_reads(source):
    """Bounded static audit of self fields assigned only by expert play_once."""
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    def attrs(node, context):
        return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name) and n.value.id == 'self'
                and isinstance(n.ctx, context)}
    if 'play_once' not in methods:
        return {}
    outside = set().union(*(attrs(f, ast.Store) for name, f in methods.items() if name != 'play_once'))
    only = attrs(methods['play_once'], ast.Store) - outside
    return {name: sorted(reads) for name, f in methods.items() if name != 'play_once'
            and (reads := attrs(f, ast.Load) & only)}


def patch_new_packet(simulator, tasks):
    before = {task: (simulator/'envs'/f'{task}.py').read_text() for task in tasks}
    hazards = {t: r for t, text in before.items() if (r := expert_only_reads(text))}
    expected = {'open_laptop': {'check_success': ['arm_tag']},
                'place_object_scale': {'check_success': ['arm_tag']},
                'put_object_cabinet': {'check_success': ['arm_tag', 'origin_z']}}
    if hazards != expected:
        raise ValueError(f'Unexpected expert-only task metadata; review before patching: {hazards}')
    diff = []
    for task, (old, new) in PATCHES.items():
        original = before[task]
        if original.count(old) != 1:
            raise ValueError(f'Unexpected pinned setup_demo source: {task}')
        updated = original.replace(old, new, 1)
        (simulator/'envs'/f'{task}.py').write_text(updated)
        diff.extend(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                    fromfile=f'before/envs/{task}.py', tofile=f'after/envs/{task}.py'))
    remaining = {t: r for t in tasks
                 if (r := expert_only_reads((simulator/'envs'/f'{t}.py').read_text()))}
    if remaining:
        raise ValueError(f'Unresolved expert-only metadata: {remaining}')
    return dict(version='fixed_task_init_20260918_r1', tasks=list(PATCHES),
                static_audit_tasks=len(tasks), before=hazards, after=remaining,
                success_functions_changed=False, rng_or_simulation_calls_added=False), ''.join(diff)
