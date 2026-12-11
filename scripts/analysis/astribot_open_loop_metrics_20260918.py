"""CPU metrics for S1 row-6D commands; no policy, SDK or simulator imports."""
import numpy as np

HORIZON = 16
PROTOCOL = {
    'position_cm': [1., 2., 5.], 'rotation_deg': [5., 10., 15.],
    'gripper_units': 10., 'joint_position_cm': 2., 'joint_rotation_deg': 10.,
    'gripper_scale': [0., 100.], 'reported_steps': [1, 4, 8, 16],
    'moving_window': {'position_cm': 1., 'rotation_deg': 5., 'gripper_units': 10.},
    'motion_definition': 'Any demonstrated arm/gripper changes by the threshold within '
                         'the valid 16-command window relative to its first GT command.',
    'joint_definition': 'Both arms simultaneously within 2 cm and 10 degrees, '
                        'both grippers within 10/100; not a collision or safety certificate.',
    'time_alignment': 'prediction slot k=0..15 targets command[t+k]; padded tail excluded',
    'invalid_predictions': 'Count as incorrect; never remove from accuracy denominators.',
    'scope': 'Open-loop imitation agreement on existing validation trajectories, '
             'not independent test-set accuracy, closed-loop success or safety approval.',
}


def rotations(x):
    x = np.asarray(x, dtype=np.float64)
    a, b = x[..., :3], x[..., 3:]
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    a = a / np.maximum(na, 1e-12)
    b = b - (a * b).sum(-1, keepdims=True) * a
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    b = b / np.maximum(nb, 1e-12)
    valid = np.isfinite(x).all(-1) & (na[..., 0] > 1e-8) & (nb[..., 0] > 1e-8)
    matrix = np.stack((a, b, np.cross(a, b)), axis=-2)
    return matrix, valid


def angles(a, b):
    ra, va = rotations(a)
    rb, vb = rotations(b)
    rel = ra @ np.swapaxes(rb, -1, -2)
    angle = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1)-1)/2, -1, 1)))
    return np.where(va & vb, angle, np.nan)


def validate_commands(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 34 or not np.isfinite(x).all():
        raise ValueError('GT/state must be finite [frames,34]')
    for p in (0, 9, 19):
        if not rotations(x[:, p+3:p+9])[1].all():
            raise ValueError('Degenerate GT/state row-6D rotation')


def errors(prediction, state, commands, frames):
    """Retain all valid target slots, including those with invalid predictions."""
    prediction = np.asarray(prediction, dtype=np.float64)
    frames = np.asarray(frames, dtype=np.int64)
    state, commands = np.asarray(state), np.asarray(commands)
    if prediction.shape != (len(frames), HORIZON, 34) or state.shape != (len(commands), 34):
        raise ValueError('Incompatible prediction/state/command shapes')
    if len(set(frames.tolist())) != len(frames) or np.any(frames < 0) or np.any(frames >= len(commands)):
        raise ValueError('Duplicate or out-of-range frame identity')
    validate_commands(state)
    validate_commands(commands)
    indices = frames[:, None] + np.arange(HORIZON)
    valid = indices < len(commands)
    target = commands[np.minimum(indices, len(commands)-1)]
    finite = np.isfinite(prediction).all(-1)
    for p in (0, 9, 19):
        finite &= rotations(prediction[..., p+3:p+9])[1]
    position, rotation = [], []
    for p in (9, 19):
        position.append(100*np.linalg.norm(prediction[..., p:p+3]-target[..., p:p+3], axis=-1))
        rotation.append(angles(prediction[..., p+3:p+9], target[..., p+3:p+9]))
    pos = np.stack(position, axis=-1)
    rot = np.stack(rotation, axis=-1)
    grip = np.abs(prediction[..., [18, 28]] - target[..., [18, 28]])
    for value in (pos, rot, grip):
        value[~(valid & finite)] = np.nan

    start = target[:, :1]
    moving = np.zeros(len(frames), bool)
    for p in (9, 19):
        moving |= ((100*np.linalg.norm(target[..., p:p+3]-start[..., p:p+3], axis=-1) >= 1.) & valid).any(1)
        moving |= ((angles(target[..., p+3:p+9], start[..., p+3:p+9]) >= 5.) & valid).any(1)
    moving |= ((np.abs(target[..., [18, 28]]-start[..., [18, 28]]) >= 10.).any(-1) & valid).any(1)
    return dict(position_cm=pos, rotation_deg=rot, gripper_units=grip, valid=valid,
                prediction_valid=finite, moving=moving,
                gripper_out_of_range=((prediction[..., [18, 28]] < 0) |
                                      (prediction[..., [18, 28]] > 100)).any(-1))


def summarize(values):
    """Pooled slot accuracy; both-arm accuracy requires both arms, not their mean."""
    rows = []
    valid = values['valid']
    for subset in ('all', 'moving', 'low_motion'):
        selected = valid.copy()
        if subset != 'all':
            selected &= (values['moving'] if subset == 'moving' else ~values['moving'])[:, None]
        for horizon in (1, 4, 8, 16, 'all16'):
            slots = selected.copy()
            if horizon != 'all16':
                slots[:, np.arange(HORIZON) != horizon-1] = False
            n = int(slots.sum())
            for arm, indices in (('left', [0]), ('right', [1]), ('both', [0, 1])):
                pos = values['position_cm'][slots][:, indices]
                rot = values['rotation_deg'][slots][:, indices]
                grip = values['gripper_units'][slots][:, indices]
                row = dict(subset=subset, horizon=horizon, arm=arm, N=n,
                           invalid_predictions=int((~values['prediction_valid'] & slots).sum()),
                           gripper_out_of_range=int((values['gripper_out_of_range'] & slots).sum()))
                def accuracy(name, passed):
                    count = int(passed.sum())
                    row[name+'_correct'] = count
                    row[name+'_pct'] = 100*count/n if n else None
                for lim in PROTOCOL['position_cm']:
                    accuracy(f'position_{lim:g}cm', (pos <= lim).all(-1))
                for lim in PROTOCOL['rotation_deg']:
                    accuracy(f'rotation_{lim:g}deg', (rot <= lim).all(-1))
                accuracy('gripper_10', (grip <= 10).all(-1))
                accuracy('joint', (pos <= 2).all(-1) & (rot <= 10).all(-1) & (grip <= 10).all(-1))
                for name, v in (('position_cm', pos), ('rotation_deg', rot), ('gripper_units', grip)):
                    finite = v[np.isfinite(v)]
                    row[name+'_mean'] = float(finite.mean()) if len(finite) else None
                    row[name+'_p95'] = float(np.percentile(finite, 95)) if len(finite) else None
                rows.append(row)
    return rows


def combine(episodes):
    return {key: np.concatenate([e[key] for e in episodes], axis=0) for key in episodes[0]}
