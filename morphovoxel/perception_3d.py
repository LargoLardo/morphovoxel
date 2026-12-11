"""Fixed local 3D perception."""
from __future__ import annotations

import os
from functools import lru_cache

import torch
from torch.nn import functional as F


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _perception_weight(channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Build on CPU once, including when first used during inference: autograd
    # needs a normal (non-inference) tensor for subsequent training backwards.
    kernels = torch.zeros((5, 3, 3, 3), dtype=dtype)
    kernels[0, 1, 1, 1] = 1
    kernels[1, 1, 1, 0], kernels[1, 1, 1, 2] = -0.5, 0.5
    kernels[2, 1, 0, 1], kernels[2, 1, 2, 1] = -0.5, 0.5
    kernels[3, 0, 1, 1], kernels[3, 2, 1, 1] = -0.5, 0.5
    kernels[4, 1, 1, 1] = -6
    for index in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        kernels[(4, *index)] = 1
    return kernels[:, None].repeat(channels, 1, 1, 1, 1).reshape(-1, 1, 3, 3, 3).to(device)


def _mps_stencil(state: torch.Tensor) -> torch.Tensor:
    padded = F.pad(state, (1, 1, 1, 1, 1, 1))
    left, right = padded[:, :, 1:-1, 1:-1, :-2], padded[:, :, 1:-1, 1:-1, 2:]
    front, back = padded[:, :, 1:-1, :-2, 1:-1], padded[:, :, 1:-1, 2:, 1:-1]
    bottom, top = padded[:, :, :-2, 1:-1, 1:-1], padded[:, :, 2:, 1:-1, 1:-1]
    return torch.stack((
        state, (right - left) / 2, (back - front) / 2, (top - bottom) / 2,
        left + right + front + back + bottom + top - 6 * state,
    ), dim=2).flatten(1, 2)


# Metal launches one kernel per eager op; inductor fuses pad, slices, stencil
# arithmetic and stack (and their backward) into a few kernels: about 2.3x faster
# training on Apple GPUs. Only training (gradients on) uses the compiled kernels, so
# validation, the benchmark and the viewer run exactly as before and never wait
# for a compile. MORPHOVOXEL_MPS_COMPILE=0 turns it off.
MPS_COMPILE = os.environ.get("MORPHOVOXEL_MPS_COMPILE", "1") != "0"


def mps_training(state: torch.Tensor) -> bool:
    """Whether this call should use the compiled Metal kernels."""
    return MPS_COMPILE and state.device.type == "mps" and torch.is_grad_enabled()


_compiled: dict = {}


def compiled(function, **options):
    """``function`` compiled for Metal, built on first use: importing the compiler
    takes most of a second, which CPU runs, tests and the dashboard should not pay."""
    if function not in _compiled:
        import torch._dynamo
        # One static graph per batch size training uses (batches, pair subsets, seed
        # checks); past the default limit of 8, dynamo silently falls back to eager.
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
        _compiled[function] = torch.compile(function, dynamic=False, **options)
    return _compiled[function]


def perceive_3d(state: torch.Tensor) -> torch.Tensor:
    """Apply identity, three central gradients, and a 6-neighbor Laplacian."""
    if state.device.type == "mps":
        # These sparse fixed filters are faster as direct arithmetic on Metal.
        return (compiled(_mps_stencil) if mps_training(state) else _mps_stencil)(state)
    channels = state.shape[1]
    weight = _perception_weight(channels, state.device, state.dtype)
    return F.conv3d(state, weight, padding=1, groups=channels)
