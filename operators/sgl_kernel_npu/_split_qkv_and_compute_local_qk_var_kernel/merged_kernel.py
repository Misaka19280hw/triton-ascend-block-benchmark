"""Reconstructed from merged.ttir for sg045_56_128_4.

Specialized to spec.json and physical grid (14, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e5f8971338959e09fa282e003e6b92449663e3481a3484904b191a1f2bb4f050
"""
import triton
import triton.language as tl


@triton.jit
def _split_qkv_and_compute_local_qk_var_kernel(
    input_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qk_var_ptr,
    batch_size,
    q_cols: tl.constexpr,
    k_cols: tl.constexpr,
    PAD_Q: tl.constexpr,
    PAD_K: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
):
    c256_i32 = tl.full((), 256, tl.int32)
    cst = tl.full((), 0.000000e+00, tl.float32)
    cst_0 = tl.full((4, 128), 0.000000e+00, tl.bfloat16)
    c384_i64 = tl.full((), 384, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c2_i64 = tl.full((), 2, tl.int64)
    cst_1 = tl.full((), 1.280000e+02, tl.float32)
    cst_2 = tl.full((128,), 128, tl.int32)
    c128_i64 = tl.full((), 128, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    group = tl.program_id(0)
    groups = tl.num_programs(0)
    factor = tl.full((), 4, tl.int32)
    pid = group * factor
    pid_3 = pid.to(tl.int64)
    num_programs = groups * factor
    v0 = batch_size.to(tl.int64)
    v1 = num_programs.to(tl.int64)
    q_offsets = tl.arange(0, 128)
    q_mask = q_offsets < cst_2
    lane = tl.arange(0, 4)
    col = tl.expand_dims(q_offsets, 0)
    colsB = tl.broadcast_to(col, (4, 128))
    colMask = tl.expand_dims(q_mask, 0)
    rowsMask = tl.broadcast_to(colMask, (4, 128))
    zeroRow = tl.broadcast_to(cst, (4,))
    denominator = tl.broadcast_to(cst_1, (4,))
    pairStep = tl.full((4,), 2, tl.int32)
    pairOff = lane * pairStep
    inStride = tl.full((4,), 384, tl.int32)
    inOff = lane * inStride
    inE = tl.expand_dims(inOff, 1)
    inB = tl.broadcast_to(inE, (4, 128))
    inOffsets = inB + colsB
    outStride = tl.full((4,), 128, tl.int32)
    outOff = lane * outStride
    outE = tl.expand_dims(outOff, 1)
    outB = tl.broadcast_to(outE, (4, 128))
    outOffsets = outB + colsB
    for idx in tl.range(pid_3, v0, v1):
        input_base = idx * c384_i64
        input_base_4 = (input_ptr + input_base)
        q_out_base = idx * c128_i64
        q_out_base_5 = (q_out_ptr + q_out_base)
        q_vals = tl.broadcast_to(input_base_4, (4, 128))
        q_vals_6 = (q_vals + inOffsets)
        q_vals_7 = tl.load(q_vals_6, mask=rowsMask, other=cst_0)
        q_vals_f32 = q_vals_7.to(tl.float32)
        q_chunk = q_vals_f32 * q_vals_f32
        q_chunk_8 = tl.sum(q_chunk, axis=1)
        t = q_chunk_8 + zeroRow
        v2 = tl.broadcast_to(q_out_base_5, (4, 128))
        v3 = (v2 + outOffsets)
        tl.store(v3, q_vals_7, mask=rowsMask)
        q_var = t / denominator
        k_in_base = (input_base_4 + c128_i32)
        k_out_base = (k_out_ptr + q_out_base)
        k_vals = tl.broadcast_to(k_in_base, (4, 128))
        k_vals_9 = (k_vals + inOffsets)
        k_vals_10 = tl.load(k_vals_9, mask=rowsMask, other=cst_0)
        k_vals_f32 = k_vals_10.to(tl.float32)
        k_chunk = k_vals_f32 * k_vals_f32
        k_chunk_11 = tl.sum(k_chunk, axis=1)
        t_12 = k_chunk_11 + zeroRow
        v4 = tl.broadcast_to(k_out_base, (4, 128))
        v5 = (v4 + outOffsets)
        tl.store(v5, k_vals_10, mask=rowsMask)
        k_var = t_12 / denominator
        v_in_base = (input_base_4 + c256_i32)
        v_out_base = (v_out_ptr + q_out_base)
        v_vals = tl.broadcast_to(v_in_base, (4, 128))
        v_vals_13 = (v_vals + inOffsets)
        v_vals_14 = tl.load(v_vals_13, mask=rowsMask, other=cst_0)
        v6 = tl.broadcast_to(v_out_base, (4, 128))
        v7 = (v6 + outOffsets)
        tl.store(v7, v_vals_14, mask=rowsMask)
        v8 = idx * c2_i64
        v9 = (qk_var_ptr + v8)
        qVarPtr = tl.broadcast_to(v9, (4,))
        qVarA = (qVarPtr + pairOff)
        tl.store(qVarA, q_var)
        v10 = (v9 + c1_i32)
        kVarPtr = tl.broadcast_to(v10, (4,))
        kVarA = (kVarPtr + pairOff)
        tl.store(kVarA, k_var)
    return
