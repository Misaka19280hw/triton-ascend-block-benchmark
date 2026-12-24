"""Reconstructed from merged.ttir for sg027_1024_64_2_8.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8cc830ff0a7ab0f218dc3b25b6498cdfcd93f12bf5b83aed182f0517f6680c2f
"""
import triton
import triton.language as tl


@triton.jit
def _conv_state_rollback_kernel(
    conv_states_ptr,
    state_indices_ptr,
    step_indices_ptr,
    draft_token_num,
    num_layers,
    num_dims: tl.constexpr,
    conv_window_size: tl.constexpr,
    layer_stride: tl.constexpr,
    req_stride: tl.constexpr,
    window_stride: tl.constexpr,
    dim_stride: tl.constexpr,
):
    c4_i64 = tl.full((), 4, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    c0_i64 = tl.full((), 0, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c5_i64 = tl.full((), 5, tl.int64)
    c327680_i32 = tl.full((), 327680, tl.int32)
    c320_i64 = tl.full((), 320, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    physical = tl.program_id(0)
    factor = tl.full((), 8, tl.int32)
    head = physical * factor
    headV = tl.broadcast_to(head, (8,))
    lane = tl.arange(0, 8)
    pid_req = headV + lane
    stateBase = tl.broadcast_to(state_indices_ptr, (8,))
    stateAddr = (stateBase + pid_req)
    state = tl.load(stateAddr)
    state64 = state.to(tl.int64)
    stepBase = tl.broadcast_to(step_indices_ptr, (8,))
    stepAddr = (stepBase + pid_req)
    step = tl.load(stepAddr)
    step64 = step.to(tl.int64)
    zeros = tl.broadcast_to(c0_i64, (8,))
    valid = step64 >= zeros
    draftMinusOne = draft_token_num - c1_i32
    draft64 = draftMinusOne.to(tl.int64)
    draftV = tl.broadcast_to(draft64, (8,))
    shift = draftV - step64
    move = shift > zeros
    active = valid & move
    dims = tl.arange(0, 64)
    reqStride = tl.broadcast_to(c320_i64, (8,))
    base = state64 * reqStride
    winN = tl.broadcast_to(c5_i64, (8,))
    winLast = tl.broadcast_to(c4_i64, (8,))
    trips = winN - shift
    start = winLast - shift
    cols = dims.to(tl.int64)
    colsE = tl.expand_dims(cols, 0)
    colsB = tl.broadcast_to(colsE, (8, 64))
    states = tl.broadcast_to(conv_states_ptr, (8, 64))
    strideV = tl.broadcast_to(c64_i64, (8,))
    other = tl.full((8, 64), 0.000000e+00, tl.bfloat16)
    for layer in tl.range(c0_i32, num_layers, c1_i32):
        layerOffset = layer * c327680_i32
        layerOffset64 = layerOffset.to(tl.int64)
        layerV = tl.broadcast_to(layerOffset64, (8,))
        baseV = base + layerV
        for i in tl.range(c0_i64, c4_i64, c1_i64):
            idx = tl.broadcast_to(i, (8,))
            inside = idx < trips
            live = active & inside
            liveE = tl.expand_dims(live, 1)
            mask = tl.broadcast_to(liveE, (8, 64))
            win = start - idx
            source = win * strideV
            src = baseV + source
            srcB_E = tl.expand_dims(src, 1)
            srcB = tl.broadcast_to(srcB_E, (8, 64))
            srcOffsets = srcB + colsB
            srcPtr = (states + srcOffsets)
            winDst = win + shift
            target = winDst * strideV
            dst = baseV + target
            dstB_E = tl.expand_dims(dst, 1)
            dstB = tl.broadcast_to(dstB_E, (8, 64))
            dstOffsets = dstB + colsB
            dstPtr = (states + dstOffsets)
            data = tl.load(srcPtr, mask=mask, other=other)
            tl.store(dstPtr, data, mask=mask)
    return
