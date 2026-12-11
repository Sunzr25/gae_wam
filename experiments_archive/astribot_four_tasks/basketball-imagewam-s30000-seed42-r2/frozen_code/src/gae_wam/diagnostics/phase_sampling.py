"""Outcome-independent phase sampling from demonstration target motion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


PHASES = (
    "no_effect_approach",
    "contact_onset",
    "active_manipulation",
    "placement_late_effect",
)


@dataclass(frozen=True)
class DemonstrationMotionProfile:
    moments: np.ndarray
    validity: np.ndarray
    velocity: np.ndarray
    horizon_effect: np.ndarray
    cumulative_displacement: np.ndarray
    contact: np.ndarray | None
    horizon: int


def unpack_packed_masks(packed: np.ndarray, width: int) -> np.ndarray:
    """Unpack the packed-width SAM sidecar representation to ``[F,V,H,W]``."""

    value = np.asarray(packed, dtype=np.uint8)
    if value.ndim != 4:
        raise ValueError(f"packed masks must be [F,V,H,W8], got {value.shape}.")
    unpacked = np.unpackbits(value, axis=-1, bitorder="little")
    if width < 1 or width > unpacked.shape[-1]:
        raise ValueError(f"width={width} is incompatible with packed masks {value.shape}.")
    return unpacked[..., :width].astype(bool, copy=False)


def mask_moments(masks: np.ndarray, validity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return V1-compatible ``[cx, cy, log(area)]`` moments for every frame/view."""

    value = np.asarray(masks, dtype=np.float32)
    valid = np.asarray(validity, dtype=bool)
    if value.ndim != 4:
        raise ValueError(f"masks must be [F,V,H,W], got {value.shape}.")
    if valid.shape != value.shape[:2]:
        raise ValueError(f"validity must be {value.shape[:2]}, got {valid.shape}.")
    _, _, height, width = value.shape
    mass = value.sum(axis=(-2, -1))
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    cx = (value * xs.reshape(1, 1, 1, width)).sum(axis=(-2, -1)) / np.maximum(mass, 1e-6)
    cy = (value * ys.reshape(1, 1, height, 1)).sum(axis=(-2, -1)) / np.maximum(mass, 1e-6)
    area = mass / float(height * width)
    eligible = valid & (area >= 1e-4)
    moments = np.stack((cx, cy, np.log(np.maximum(area, 1e-6))), axis=-1)
    moments = np.where(eligible[..., None], moments, 0.0).astype(np.float32)
    return moments, eligible


def build_motion_profile(
    masks: np.ndarray,
    validity: np.ndarray,
    *,
    horizon: int = 16,
    contact: np.ndarray | None = None,
) -> DemonstrationMotionProfile:
    """Summarize demonstration-only displacement and velocity signals."""

    moments, eligible = mask_moments(masks, validity)
    frames, views = eligible.shape
    if horizon < 1 or frames <= horizon:
        raise ValueError(f"Need more than horizon={horizon} frames, got {frames}.")
    contact_value = None
    if contact is not None:
        contact_value = np.asarray(contact, dtype=bool).reshape(-1)
        if len(contact_value) != frames:
            raise ValueError(f"contact must have {frames} entries, got {len(contact_value)}.")

    velocity = np.zeros(frames, dtype=np.float32)
    pair_valid = eligible[1:] & eligible[:-1]
    step_delta = moments[1:, :, :2] - moments[:-1, :, :2]
    step_norm = np.linalg.norm(step_delta, axis=-1)
    for frame in range(1, frames):
        values = step_norm[frame - 1][pair_valid[frame - 1]]
        velocity[frame] = float(np.median(values)) if values.size else 0.0

    candidates = frames - horizon
    horizon_effect = np.zeros(candidates, dtype=np.float32)
    cumulative = np.zeros(candidates, dtype=np.float32)
    for frame in range(candidates):
        pair = eligible[frame] & eligible[frame + horizon]
        delta = moments[frame + horizon] - moments[frame]
        delta[:, 2] = np.clip(delta[:, 2], -2.0, 2.0)
        magnitudes = np.linalg.norm(delta, axis=-1)
        horizon_effect[frame] = float(np.median(magnitudes[pair])) if pair.any() else 0.0

        initial_pair = eligible[0] & eligible[frame]
        initial_delta = moments[frame, :, :2] - moments[0, :, :2]
        initial_norm = np.linalg.norm(initial_delta, axis=-1)
        cumulative[frame] = (
            float(np.median(initial_norm[initial_pair])) if initial_pair.any() else 0.0
        )
    return DemonstrationMotionProfile(
        moments=moments,
        validity=eligible,
        velocity=velocity,
        horizon_effect=horizon_effect,
        cumulative_displacement=cumulative,
        contact=contact_value,
        horizon=int(horizon),
    )


def _choose_spaced(
    ordered_candidates: Sequence[int],
    *,
    count: int,
    used: set[int],
    minimum_gap: int,
) -> list[int]:
    selected: list[int] = []
    for raw in ordered_candidates:
        frame = int(raw)
        if frame in used:
            continue
        if any(abs(frame - other) < minimum_gap for other in selected):
            continue
        selected.append(frame)
        used.add(frame)
        if len(selected) == count:
            return selected
    for raw in ordered_candidates:
        frame = int(raw)
        if frame not in used:
            selected.append(frame)
            used.add(frame)
            if len(selected) == count:
                return selected
    return selected


def select_phase_states(
    profile: DemonstrationMotionProfile,
    *,
    states_per_phase: int = 2,
) -> dict[str, list[int]]:
    """Select fixed phase-balanced states without using any model outcome."""

    effect = np.asarray(profile.horizon_effect, dtype=np.float32)
    cumulative = np.asarray(profile.cumulative_displacement, dtype=np.float32)
    candidate_count = len(effect)
    if candidate_count < len(PHASES) * states_per_phase:
        raise ValueError("Demonstration is too short for eight unique phase states.")
    candidate_frames = np.arange(candidate_count, dtype=np.int64)
    velocity = np.asarray(profile.velocity[:candidate_count], dtype=np.float32)
    smooth_velocity = np.convolve(velocity, np.ones(3, dtype=np.float32) / 3.0, mode="same")
    positive_velocity = smooth_velocity[smooth_velocity > 0]
    velocity_threshold = max(
        0.002,
        0.20 * float(np.percentile(positive_velocity, 90)) if positive_velocity.size else 0.002,
    )

    if profile.contact is not None and bool(np.asarray(profile.contact[:candidate_count]).any()):
        onset = int(np.flatnonzero(np.asarray(profile.contact[:candidate_count]))[0])
    else:
        onset_candidates = np.flatnonzero(smooth_velocity >= velocity_threshold)
        if onset_candidates.size:
            onset = int(onset_candidates[0])
        else:
            onset = int(np.argmax(effect))

    used: set[int] = set()
    output: dict[str, list[int]] = {}
    gap = max(2, profile.horizon // 4)

    approach_pool = candidate_frames[candidate_frames < max(onset, profile.horizon)]
    if approach_pool.size < states_per_phase:
        approach_pool = candidate_frames[: max(states_per_phase * 3, candidate_count // 4)]
    approach_order = sorted(
        approach_pool.tolist(),
        key=lambda frame: (float(effect[frame]), float(smooth_velocity[frame]), frame),
    )
    output[PHASES[0]] = _choose_spaced(
        approach_order, count=states_per_phase, used=used, minimum_gap=gap
    )

    onset_targets = [
        int(np.clip(onset - profile.horizon // 2, 0, candidate_count - 1)),
        int(np.clip(onset - profile.horizon // 4, 0, candidate_count - 1)),
        int(np.clip(onset, 0, candidate_count - 1)),
        int(np.clip(onset + profile.horizon // 4, 0, candidate_count - 1)),
    ]
    onset_order = sorted(
        candidate_frames.tolist(),
        key=lambda frame: (
            min(abs(frame - target) for target in onset_targets),
            -float(effect[frame]),
            frame,
        ),
    )
    output[PHASES[1]] = _choose_spaced(
        onset_order, count=states_per_phase, used=used, minimum_gap=gap
    )

    active_start = max(0, onset)
    late_start = min(
        candidate_count - states_per_phase,
        max(active_start + profile.horizon, int(0.65 * candidate_count)),
    )


    active_pool = candidate_frames[
        (candidate_frames >= active_start) & (candidate_frames < late_start)
    ]
    if active_pool.size < states_per_phase:
        active_pool = candidate_frames[candidate_frames >= active_start]
    active_order = sorted(
        active_pool.tolist(),
        key=lambda frame: (-float(effect[frame]), -float(smooth_velocity[frame]), frame),
    )
    output[PHASES[2]] = _choose_spaced(
        active_order, count=states_per_phase, used=used, minimum_gap=gap
    )

    late_pool = candidate_frames[candidate_frames >= late_start]


    late_order = sorted(
        late_pool.tolist(),
        key=lambda frame: (
            -float(effect[frame]),
            -float(cumulative[frame]),
            -frame,
        ),
    )
    output[PHASES[3]] = _choose_spaced(
        late_order, count=states_per_phase, used=used, minimum_gap=gap
    )

    fallback = sorted(
        candidate_frames.tolist(), key=lambda frame: (-float(effect[frame]), frame)
    )
    for phase in PHASES:
        if len(output[phase]) < states_per_phase:
            output[phase].extend(
                _choose_spaced(
                    fallback,
                    count=states_per_phase - len(output[phase]),
                    used=used,
                    minimum_gap=1,
                )
            )
        output[phase] = sorted(output[phase])
    flattened = [frame for phase in PHASES for frame in output[phase]]
    if len(flattened) != len(PHASES) * states_per_phase or len(set(flattened)) != len(flattened):
        raise RuntimeError(f"Phase selector failed to produce unique balanced states: {output}.")
    return output
