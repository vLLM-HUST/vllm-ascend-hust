# SPDX-License-Identifier: Apache-2.0
"""Single-row BF16 MoE dispatch for the local Qwen3.5 expert table."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

TOP_K = 8
NUM_EXPERTS = 256
HIDDEN_SIZE = 2048


def _jit(fn):
    # Keep the module importable when Triton is unavailable; callers check
    # HAS_TRITON (via the dispatcher gate) before launching the kernel.
    return triton.jit(fn) if HAS_TRITON else fn


@_jit
def _moe_decode_dispatch(
    hidden,
    expert_ids,
    expanded,
    inverse,
    groups,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Every routed row holds the same activation, irrespective of the expert order.
    pid = tl.program_id(0)
    column = tl.arange(0, WIDTH)
    tl.store(expanded + pid * WIDTH + column, tl.load(hidden + column))

    slot = tl.arange(0, K)
    ids = tl.load(expert_ids + slot)
    smaller = ids[None, :] < ids[:, None]
    tied_before = (ids[None, :] == ids[:, None]) & (slot[None, :] < slot[:, None])
    preceding = tl.sum(tied_before.to(tl.int32), axis=1)
    if pid == 0:
        # Unpermute consumes the sorted position of each original slot.
        tl.store(inverse + slot, tl.sum(smaller.to(tl.int32), axis=1) + preceding)

    # Use one leader per expert so repeated IDs form one group of the right size.
    leader = preceding == 0
    rank = tl.sum((smaller & leader[None, :]).to(tl.int32), axis=1)
    active = tl.sum(leader.to(tl.int32), axis=0)
    row = pid * BLOCK + tl.arange(0, BLOCK)
    selected = row[:, None] == rank[None, :]
    count = tl.sum(selected.to(tl.int32), axis=1)
    occupied_id = tl.sum(tl.where(selected & leader[None, :], ids[None, :], 0), axis=1)

    # Type 2 requires both the nonempty prefix and the empty suffix in ID order.
    # Expert e has e - rank(e) empty predecessors. Invert that relation to
    # select the j-th empty expert without a sort, scatter or host readback.
    j = row - active
    skipped = (ids - rank)[None, :] <= j[:, None]
    empty_id = j + tl.sum((skipped & leader[None, :]).to(tl.int32), axis=1)
    group_id = tl.where(row < active, occupied_id, empty_id)
    pairs = tl.reshape(tl.join(group_id, count), (BLOCK * 2,))
    tl.store(groups + pid * BLOCK * 2 + tl.arange(0, BLOCK * 2), pairs.to(tl.int64))


def moe_decode_dispatch(
    hidden_states: torch.Tensor, topk_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return repeated activations, inverse permutation and ordered (expert, size) pairs."""
    if not HAS_TRITON:
        raise RuntimeError("moe_decode_dispatch requires Triton to be available")
    expanded = hidden_states.new_empty((TOP_K, HIDDEN_SIZE))
    inverse = topk_ids.new_empty((TOP_K,))
    groups = topk_ids.new_empty((NUM_EXPERTS, 2), dtype=torch.int64)
    _moe_decode_dispatch[(TOP_K,)](
        hidden_states, topk_ids, expanded, inverse, groups, TOP_K, HIDDEN_SIZE, NUM_EXPERTS // TOP_K
    )
    return expanded, inverse, groups
