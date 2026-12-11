"""Exact simulator snapshot/restore helpers for targeted replay."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class SimulatorSnapshot:
    sim_state: np.ndarray
    integration_state: np.ndarray | None
    integration_state_spec: int | None
    runtime_state: dict[str, Any]
    python_rng_state: object
    numpy_rng_state: tuple
    torch_rng_state: torch.Tensor
    cuda_rng_states: list[torch.Tensor] | None


def _sim_state(env: Any) -> np.ndarray:
    if hasattr(env, "get_sim_state"):
        return np.asarray(env.get_sim_state(), dtype=np.float64).copy()
    return np.asarray(env.sim.get_state().flatten(), dtype=np.float64).copy()


def _integration_state(env: Any) -> tuple[np.ndarray | None, int | None]:
    """Capture the MuJoCo integration state, including solver warm-start data."""

    model = getattr(getattr(env.sim, "model", None), "_model", None)
    data = getattr(getattr(env.sim, "data", None), "_data", None)
    if model is None or data is None:
        return None, None
    import mujoco

    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, state, spec)
    return state, spec


def _copy_fields(obj: Any, names: tuple[str, ...]) -> dict[str, Any]:
    return {
        name: deepcopy(getattr(obj, name))
        for name in names
        if hasattr(obj, name)
    }


def _runtime_state(env: Any) -> dict[str, Any]:
    """Capture non-MuJoCo state that affects the next control step."""

    inner = getattr(env, "env", env)
    model = getattr(getattr(inner, "sim", None), "model", None)
    state: dict[str, Any] = {
        "environment": _copy_fields(inner, ("timestep", "cur_time", "done")),


        "model": _copy_fields(model, ("site_rgba",)) if model is not None else {},
        "robots": [],
        "observables": {},
        "obs_cache": deepcopy(getattr(inner, "_obs_cache", {})),
    }
    for robot in getattr(inner, "robots", []):
        controller = robot.controller
        controller_state = _copy_fields(
            controller,
            (
                "goal_pos",
                "goal_ori",
                "relative_ori",
                "ori_ref",
                "kp",
                "kd",
                "torques",
                "new_update",
                "ee_pos",
                "ee_ori_mat",
                "ee_pos_vel",
                "ee_ori_vel",
                "joint_pos",
                "joint_vel",
                "J_pos",
                "J_ori",
                "J_full",
                "mass_matrix",
            ),
        )
        interpolators = {}
        for name in ("interpolator_pos", "interpolator_ori"):
            interpolator = getattr(controller, name, None)
            if interpolator is not None:
                interpolators[name] = _copy_fields(
                    interpolator, ("start", "goal", "step")
                )
        buffers = {}
        for name in (
            "recent_qpos",
            "recent_actions",
            "recent_torques",
            "recent_ee_forcetorques",
            "recent_ee_pose",
            "recent_ee_vel",
            "recent_ee_vel_buffer",
            "recent_ee_acc",
        ):
            buffer = getattr(robot, name, None)
            if buffer is not None:
                buffers[name] = deepcopy(vars(buffer))
        gripper = getattr(robot, "gripper", None)
        state["robots"].append(
            {
                "robot": _copy_fields(robot, ("torques",)),
                "controller": controller_state,
                "interpolators": interpolators,


                "gripper": (
                    _copy_fields(gripper, ("current_action",))
                    if gripper is not None
                    else {}
                ),
                "buffers": buffers,
            }
        )
    for name, observable in getattr(inner, "_observables", {}).items():
        state["observables"][name] = _copy_fields(
            observable,
            (
                "_time_since_last_sample",
                "_current_delay",
                "_current_observed_value",
                "_sampled",
            ),
        )
    return state


def _restore_runtime_state(env: Any, state: dict[str, Any]) -> None:
    inner = getattr(env, "env", env)
    for name, value in state["environment"].items():
        setattr(inner, name, deepcopy(value))
    model = getattr(getattr(inner, "sim", None), "model", None)
    if model is not None:
        for name, value in state.get("model", {}).items():
            getattr(model, name)[...] = value
    if hasattr(inner, "_obs_cache"):
        inner._obs_cache = deepcopy(state["obs_cache"])
    for robot, robot_state in zip(getattr(inner, "robots", []), state["robots"]):
        for name, value in robot_state.get("robot", {}).items():
            setattr(robot, name, deepcopy(value))
        controller = robot.controller
        for name, value in robot_state["controller"].items():
            setattr(controller, name, deepcopy(value))
        for name, interpolator_state in robot_state["interpolators"].items():
            interpolator = getattr(controller, name)
            for field, value in interpolator_state.items():
                setattr(interpolator, field, deepcopy(value))
        gripper = getattr(robot, "gripper", None)
        if gripper is not None:
            for name, value in robot_state.get("gripper", {}).items():
                setattr(gripper, name, deepcopy(value))
        for name, buffer_state in robot_state.get("buffers", {}).items():
            buffer = getattr(robot, name)
            for field, value in buffer_state.items():
                setattr(buffer, field, deepcopy(value))
    observables = getattr(inner, "_observables", {})
    for name, observable_state in state["observables"].items():
        observable = observables[name]
        for field, value in observable_state.items():
            setattr(observable, field, deepcopy(value))


def capture_simulator_snapshot(env: Any) -> SimulatorSnapshot:
    integration_state, integration_state_spec = _integration_state(env)
    return SimulatorSnapshot(
        sim_state=_sim_state(env),
        integration_state=integration_state,
        integration_state_spec=integration_state_spec,
        runtime_state=_runtime_state(env),
        python_rng_state=random.getstate(),
        numpy_rng_state=np.random.get_state(),
        torch_rng_state=torch.random.get_rng_state().clone(),
        cuda_rng_states=(
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    )


def restore_simulator_snapshot(env: Any, snapshot: SimulatorSnapshot) -> dict[str, Any]:
    """Restore physics and process RNGs, returning the regenerated observation."""

    random.setstate(snapshot.python_rng_state)
    np.random.set_state(snapshot.numpy_rng_state)
    torch.random.set_rng_state(snapshot.torch_rng_state)
    if snapshot.cuda_rng_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot.cuda_rng_states)

    if hasattr(env, "regenerate_obs_from_state"):
        observation = env.regenerate_obs_from_state(snapshot.sim_state.copy())
    else:
        if hasattr(env, "set_state"):
            env.set_state(snapshot.sim_state.copy())
        else:
            env.sim.set_state_from_flattened(snapshot.sim_state.copy())
        env.sim.forward()
        if hasattr(env, "_post_process"):
            env._post_process()
        if hasattr(env, "_update_observables"):
            env._update_observables(force=True)
        inner = getattr(env, "env", env)
        observation = inner._get_observations()


    if snapshot.integration_state is not None:
        import mujoco

        mujoco.mj_setState(
            env.sim.model._model,
            env.sim.data._data,
            snapshot.integration_state,
            snapshot.integration_state_spec,
        )
    _restore_runtime_state(env, snapshot.runtime_state)
    return observation


def snapshot_state_error(env: Any, snapshot: SimulatorSnapshot) -> float:
    current = _sim_state(env)
    if current.shape != snapshot.sim_state.shape:
        return float("inf")
    return float(np.max(np.abs(current - snapshot.sim_state), initial=0.0))
