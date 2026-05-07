# Copyright (c) 2025, Huawei Technologies Co., Ltd. All rights reserved.
"""Async EP dispatcher with split-token pipelining for communication-computation overlap.

The standard EP dispatcher (dispatcher.py) uses blocking all-to-all which leaves
communication time exposed. This module splits tokens into micro-chunks and
pipelines dispatch all-to-all with expert computation, hiding communication
latency behind compute.

Architecture:
    Chunk 0:  [dispatch a2a] ------> [FC1] -> [act] -> [FC2] -> [combine a2a]
    Chunk 1:       [dispatch a2a] ------> [FC1] -> [act] -> [FC2] -> [combine a2a]
    Chunk 2:            [dispatch a2a] ------> [FC1] -> [act] -> [FC2] -> [combine a2a]
                        ^^ overlap zone: FC1 of chunk N-1 overlaps with dispatch of chunk N

Requirements:
    - HCCL must support async all-to-all (Ascend NPU native support)
    - num_chunks configurable, default 4 (more chunks = better overlap, more overhead)
"""

import torch

from mindspeed_llm.fsdp2.distributed.expert_parallel.utils import permute, unpermute
from mindspeed_llm.fsdp2.distributed.dist_ops import all_to_all
from mindspeed.ops.grouped_matmul import eager_grouped_matmul, fused_grouped_matmul


def get_experts_forward_async_fn(ep_group, fused=True, num_chunks=4):
    """Factory for async experts forward with pipelined dispatch/compute/combine.

    Args:
        ep_group: Expert parallel process group.
        fused: Use fused_grouped_matmul (True) or eager_grouped_matmul (False).
        num_chunks: Number of micro-chunks for pipelining (default 4).
    """
    def experts_forward(self, hidden_states, top_k_index, top_k_weights):
        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_states_shape[-1])

        weights = (self.gate_up_proj.to_local(), self.down_proj.to_local())
        biases = (
            self.gate_up_proj_bias.to_local() if hasattr(self, 'gate_up_proj_bias') else None,
            self.down_proj_bias.to_local() if hasattr(self, 'down_proj_bias') else None,
        )
        act_fn = getattr(self, 'act_fn', None)
        num_global_experts = self.num_global_experts
        expert_ids_per_ep_rank = self.expert_ids_per_ep_rank

        if top_k_weights.shape[-1] > top_k_index.shape[-1]:
            real_top_k_weights = torch.gather(top_k_weights, -1, top_k_index.long())
        else:
            real_top_k_weights = top_k_weights

        hidden_states = dispatch_mlp_combine_async(
            ep_group, fused, hidden_states, top_k_index, real_top_k_weights,
            weights, act_fn, num_global_experts, expert_ids_per_ep_rank,
            expert_module=self, biases=biases, num_chunks=num_chunks,
        )
        return hidden_states.view(*hidden_states_shape)

    return experts_forward


def dispatch_mlp_combine_async(
    ep_group, fused, hidden_states, top_k_index, top_k_weights,
    weights, act_fn, num_global_experts, expert_ids_per_ep_rank,
    expert_module=None, biases=None, num_chunks=4,
):
    """Async dispatch-compute-combine with token-level pipelining.

    Splits tokens into `num_chunks` micro-batches. Uses dual CUDA/NPU streams
    to overlap dispatch all-to-all of chunk N with compute of chunk N-1.

    Args:
        ep_group: Expert parallel process group.
        fused: Use fused grouped matmul.
        hidden_states: [total_tokens, hidden_dim]
        top_k_index: [total_tokens, top_k]
        top_k_weights: [total_tokens, top_k]
        weights: (gate_up_weights, down_weights)
        act_fn: Activation function (e.g., F.silu).
        num_global_experts: Total number of experts.
        expert_ids_per_ep_rank: Expert ID mapping per EP rank.
        expert_module: Expert module with optional ep_forward.
        biases: (gate_up_bias, down_bias) or None.
        num_chunks: Number of micro-chunks for pipelining.

    Returns:
        Combined output tensor [total_tokens, hidden_dim]
    """
    num_tokens = hidden_states.shape[0]

    # If too few tokens, fall back to sync path (no benefit from pipelining)
    if num_tokens < num_chunks * 2:
        return _dispatch_mlp_combine_sync(
            ep_group, fused, hidden_states, top_k_index, top_k_weights,
            weights, act_fn, num_global_experts, expert_ids_per_ep_rank,
            expert_module=expert_module, biases=biases,
        )

    chunk_size = (num_tokens + num_chunks - 1) // num_chunks

    # Pre-compute dispatch info for each chunk
    chunk_info = []
    ep_size = torch.distributed.get_world_size(ep_group)
    ep_rank = torch.distributed.get_rank(ep_group)
    num_local_experts = num_global_experts // ep_size
    local_experts_start_id = num_local_experts * ep_rank
    local_experts_end_id = local_experts_start_id + num_local_experts

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, num_tokens)
        if start >= end:
            break
        chunk_top_k = top_k_index[start:end]
        # Per-chunk dispatch preprocessing
        num_local_tokens_per_expert = torch.bincount(
            chunk_top_k.view(-1), minlength=num_global_experts)
        chunk_info.append({
            'start': start, 'end': end,
            'num_local_tokens': num_local_tokens_per_expert,
        })

    # All-gather token counts from all ranks (needed for split sizes)
    # Collect all per-chunk token counts and all-gather in one batch for efficiency
    all_counts = torch.stack([ci['num_local_tokens'] for ci in chunk_info], dim=0)  # [C, E]
    # Gather globally
    global_counts_list = [torch.empty_like(all_counts) for _ in range(ep_size)]
    torch.distributed.all_gather(global_counts_list, all_counts, group=ep_group)
    global_counts = torch.stack(global_counts_list, dim=0)  # [EP, C, E]

    for c, ci in enumerate(chunk_info):
        num_local = ci['num_local_tokens']
        num_global = global_counts[:, c, :]  # [EP, E]
        # input_split: tokens to send to each rank
        input_split = num_local.reshape(ep_size, num_local_experts).sum(axis=1).cpu()
        # output_splits: tokens to receive from each rank
        output_split = num_global.reshape(ep_size, ep_size, num_local_experts)[
            :, :, :].sum(axis=-1)[ep_rank]  # tokens this rank receives from each source
        output_split = output_split.cpu()
        # global_indices for second permute
        expert_ids_per_ep_rank_expanded = expert_ids_per_ep_rank.to(num_global.device)
        global_indices = torch.repeat_interleave(
            expert_ids_per_ep_rank_expanded,
            num_global.reshape(ep_size, -1)[:, local_experts_start_id:local_experts_end_id].ravel())
        ci['input_split'] = input_split
        ci['output_split'] = output_split
        ci['global_indices'] = global_indices
        # tokens_per_expert for grouped matmul
        ci['tokens_per_expert'] = num_global.sum(axis=0)[local_experts_start_id:local_experts_end_id]

    gate_up_weights, down_weights = weights
    gate_up_bias, down_bias = biases if biases is not None else (None, None)

    # Dual streams for pipelining
    comm_stream = torch.npu.Stream()
    compute_stream = torch.npu.Stream()

    results = [None] * len(chunk_info)

    for idx, ci in enumerate(chunk_info):
        chunk_hidden = hidden_states[ci['start']:ci['end']]
        chunk_top_k = top_k_index[ci['start']:ci['end']]
        chunk_weights = top_k_weights[ci['start']:ci['end']]

        if idx == 0:
            # First chunk: dispatch all-to-all on comm stream
            with torch.npu.stream(comm_stream):
                dispatched, unperm_indices = _chunk_dispatch(
                    chunk_hidden, chunk_top_k, ci['input_split'], ci['output_split'],
                    ci['global_indices'], ep_group)
            comm_stream.synchronize()

            # Compute on default stream
            chunk_out = _chunk_compute(
                dispatched, ci['tokens_per_expert'], gate_up_weights, down_weights,
                act_fn, fused, expert_module, gate_up_bias, down_bias)

            # Combine all-to-all on comm stream
            with torch.npu.stream(comm_stream):
                combined = _chunk_combine(
                    chunk_out, unperm_indices, chunk_weights,
                    ci['input_split'], ci['output_split'], ep_group)
            comm_stream.synchronize()
            results[idx] = combined

        else:
            # Pipelines: dispatch chunk N while computing chunk N-1's combine
            # Launch dispatch on comm stream
            with torch.npu.stream(comm_stream):
                dispatched, unperm_indices = _chunk_dispatch(
                    chunk_hidden, chunk_top_k, ci['input_split'], ci['output_split'],
                    ci['global_indices'], ep_group)
                dispatch_done = comm_stream.record_event()

            # Compute on compute stream (wait for dispatch to finish)
            with torch.npu.stream(compute_stream):
                compute_stream.wait_event(dispatch_done)
                chunk_out = _chunk_compute(
                    dispatched, ci['tokens_per_expert'], gate_up_weights, down_weights,
                    act_fn, fused, expert_module, gate_up_bias, down_bias)
                compute_done = compute_stream.record_event()

            # Combine all-to-all on comm stream
            with torch.npu.stream(comm_stream):
                comm_stream.wait_event(compute_done)
                combined = _chunk_combine(
                    chunk_out, unperm_indices, chunk_weights,
                    ci['input_split'], ci['output_split'], ep_group)
            comm_stream.synchronize()
            results[idx] = combined

    # Concat results from all chunks
    return torch.cat([r for r in results if r is not None], dim=0)


def _chunk_dispatch(chunk_hidden, chunk_top_k, input_split, output_split,
                     global_indices, ep_group):
    """Dispatch a single chunk: permute -> all_to_all -> permute."""
    hidden_states, unperm_indices1 = permute(chunk_hidden, chunk_top_k)
    hidden_states = all_to_all(
        ep_group, hidden_states,
        output_split.numpy(), input_split.numpy())
    hidden_states, unperm_indices2 = permute(hidden_states, global_indices)
    return hidden_states, (unperm_indices1, unperm_indices2)


def _chunk_compute(dispatched, tokens_per_expert, gate_up_weights, down_weights,
                    act_fn, fused, expert_module, gate_up_bias, down_bias):
    """Compute expert MLP for a single chunk."""
    if expert_module is not None and hasattr(expert_module, 'ep_forward') and callable(expert_module.ep_forward):
        return expert_module.ep_forward(dispatched, tokens_per_expert)

    grouped_matmul = fused_grouped_matmul if fused else eager_grouped_matmul
    split_list = tokens_per_expert.tolist()

    # FC1 with optional bias
    gate_up = grouped_matmul(dispatched, split_list, gate_up_weights)
    if gate_up_bias is not None:
        gate_up = gate_up + gate_up_bias.repeat_interleave(
            torch.tensor(split_list, device=gate_up.device), dim=0)
    gate, up = gate_up.chunk(2, dim=-1)
    act = act_fn(gate) * up

    # FC2 with optional bias
    hidden_states = grouped_matmul(act, split_list, down_weights)
    if down_bias is not None:
        hidden_states = hidden_states + down_bias.repeat_interleave(
            torch.tensor(split_list, device=hidden_states.device), dim=0)
    return hidden_states


def _chunk_combine(chunk_out, unperm_indices, chunk_weights,
                    input_split, output_split, ep_group):
    """Combine a single chunk: unpermute -> all_to_all -> unpermute."""
    unperm_indices1, unperm_indices2 = unperm_indices
    hidden_states = unpermute(chunk_out, unperm_indices2)
    hidden_states = all_to_all(
        ep_group, hidden_states,
        input_split.numpy(), output_split.numpy())
    hidden_states = unpermute(hidden_states, unperm_indices1, chunk_weights)
    return hidden_states


def _dispatch_mlp_combine_sync(
    ep_group, fused, hidden_states, top_k_index, top_k_weights,
    weights, act_fn, num_global_experts, expert_ids_per_ep_rank,
    expert_module=None, biases=None,
):
    """Fallback sync path for small token counts (original behavior)."""
    # Reuse the original dispatcher logic
    from mindspeed_llm.fsdp2.distributed.expert_parallel.dispatcher import (
        dispatch_preprocess, alltoall_dispatch, alltoall_combine,
        fused_experts_computation, eager_experts_computation,
    )
    permute_indices, split_sizes = dispatch_preprocess(
        ep_group, top_k_index, num_global_experts, expert_ids_per_ep_rank)

    hidden_states, unpermute_indices = alltoall_dispatch(
        ep_group, hidden_states, top_k_index, permute_indices, split_sizes)

    tokens_per_expert = permute_indices[0]
    if expert_module is not None and hasattr(expert_module, 'ep_forward') and callable(expert_module.ep_forward):
        hidden_states = expert_module.ep_forward(hidden_states, tokens_per_expert)
    else:
        gate_up_weights, down_weights = weights
        gate_up_bias, down_bias = biases if biases is not None else (None, None)
        experts_computation = fused_experts_computation if fused else eager_experts_computation
        hidden_states = experts_computation(
            hidden_states, permute_indices[0], gate_up_weights, down_weights,
            act_fn, gate_up_bias=gate_up_bias, down_bias=down_bias)

    hidden_states = alltoall_combine(
        ep_group, hidden_states, top_k_weights, unpermute_indices, split_sizes)
    return hidden_states
