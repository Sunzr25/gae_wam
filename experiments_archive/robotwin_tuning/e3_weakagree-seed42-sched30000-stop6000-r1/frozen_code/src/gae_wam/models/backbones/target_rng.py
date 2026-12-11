"""Deterministic RNG isolation for optional Target3D computation."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch


_MASK_64 = (1 << 64) - 1
_TORCH_SEED_MAX = (1 << 63) - 1


def derive_target_seed(
    base_seed: int,
    *,
    rank: int,
    global_step: int,
    microstep: int,
    stream: int = 0,
) -> int:
    """Mix a stable Target3D RNG key into a valid torch seed."""

    values = (base_seed, rank, global_step, microstep, stream)
    state = 0x9E3779B97F4A7C15
    for value in values:
        state = (state + (int(value) & _MASK_64) + 0x9E3779B97F4A7C15) & _MASK_64
        state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & _MASK_64
        state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & _MASK_64
        state ^= state >> 31
    return int(state % _TORCH_SEED_MAX)


def _cuda_device_index(device: torch.device | str | None) -> int | None:
    if device is None:
        return None
    resolved = torch.device(device)
    if resolved.type != "cuda" or not torch.cuda.is_available():
        return None
    if resolved.index is not None:
        return int(resolved.index)
    return int(torch.cuda.current_device())


@contextmanager
def isolated_target_rng(
    seed: int,
    *,
    device: torch.device | str | None = None,
) -> Iterator[None]:
    """Temporarily seed CPU and one CUDA RNG, restoring both on exit."""

    cpu_state = torch.get_rng_state()
    cuda_index = _cuda_device_index(device)
    cuda_state = None
    if cuda_index is not None:
        cuda_state = torch.cuda.get_rng_state(cuda_index)
    try:
        cpu_generator = torch.Generator(device="cpu").manual_seed(int(seed))
        torch.set_rng_state(cpu_generator.get_state())
        if cuda_index is not None:
            cuda_generator = torch.Generator(
                device=torch.device("cuda", cuda_index)
            ).manual_seed(int(seed))
            torch.cuda.set_rng_state(cuda_generator.get_state(), cuda_index)
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_index is not None and cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, cuda_index)
