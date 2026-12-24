"""Reconstructed from merged.ttir for sg033.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b2868b0e8f11c724d52c0fe96e522502d9a67a3daaaa2235a9dc84f22ed50371
"""
import triton
import triton.language as tl


@triton.jit
def fused_rope_qk_mqa_kernel(
    query_ptr,
    key_ptr,
    cos_sin_ptr,
    out_q_ptr,
    out_k_ptr,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_ct,
    stride_cd,
    stride_oqt,
    stride_oqh,
    stride_oqd,
    stride_okt,
    stride_okh,
    stride_okd,
    Hk: tl.constexpr,
    D_HEAD: tl.constexpr,
    D_ROPE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr,
):
    cst = tl.full((8, 32), 32, tl.int32)
    mPid = tl.program_id(0)
    mFactor = tl.full((), 8, tl.int32)
    pid_t = mPid * mFactor
    pid_h = tl.program_id(1)
    mC = tl.arange(0, 32)
    mC1 = tl.expand_dims(mC, 0)
    d = tl.broadcast_to(mC1, (8, 32))
    mLanes = tl.arange(0, 8)
    mWidth_ct = tl.broadcast_to(stride_ct, (8,))
    mBase_ct = mLanes * mWidth_ct
    mBase_ct1 = tl.expand_dims(mBase_ct, 1)
    mBase_ct2 = tl.broadcast_to(mBase_ct1, (8, 32))
    mCols_ct = mBase_ct2 + d
    idx_odd_ct = mCols_ct + cst
    mWidth_qt = tl.broadcast_to(stride_qt, (8,))
    mBase_qt = mLanes * mWidth_qt
    mBase_qt1 = tl.expand_dims(mBase_qt, 1)
    mBase_qt2 = tl.broadcast_to(mBase_qt1, (8, 32))
    mCols_qt = mBase_qt2 + d
    idx_odd_qt = mCols_qt + cst
    mWidth_oqt = tl.broadcast_to(stride_oqt, (8,))
    mBase_oqt = mLanes * mWidth_oqt
    mBase_oqt1 = tl.expand_dims(mBase_oqt, 1)
    mBase_oqt2 = tl.broadcast_to(mBase_oqt1, (8, 32))
    mCols_oqt = mBase_oqt2 + d
    idx_odd_oqt = mCols_oqt + cst
    mWidth_kt = tl.broadcast_to(stride_kt, (8,))
    mBase_kt = mLanes * mWidth_kt
    mBase_kt1 = tl.expand_dims(mBase_kt, 1)
    mBase_kt2 = tl.broadcast_to(mBase_kt1, (8, 32))
    mCols_kt = mBase_kt2 + d
    idx_odd_kt = mCols_kt + cst
    mWidth_okt = tl.broadcast_to(stride_okt, (8,))
    mBase_okt = mLanes * mWidth_okt
    mBase_okt1 = tl.expand_dims(mBase_okt, 1)
    mBase_okt2 = tl.broadcast_to(mBase_okt1, (8, 32))
    mCols_okt = mBase_okt2 + d
    idx_odd_okt = mCols_okt + cst
    cos = pid_t * stride_ct
    cos_0 = (cos_sin_ptr + cos)
    cos_1 = tl.broadcast_to(cos_0, (8, 32))
    cos_2 = (cos_1 + mCols_ct)
    cos_3 = tl.load(cos_2)
    sin = (cos_1 + idx_odd_ct)
    sin_4 = tl.load(sin)
    q_base = pid_t * stride_qt
    q_base_5 = (query_ptr + q_base)
    q_base_6 = pid_h * stride_qh
    q_base_7 = (q_base_5 + q_base_6)
    q1 = tl.broadcast_to(q_base_7, (8, 32))
    q1_8 = (q1 + mCols_qt)
    q1_9 = tl.load(q1_8)
    q2 = (q1 + idx_odd_qt)
    q2_10 = tl.load(q2)
    q_out1 = q1_9 * cos_3
    q_out1_11 = q2_10 * sin_4
    q_out1_12 = q_out1 - q_out1_11
    q_out2 = q1_9 * sin_4
    q_out2_13 = q2_10 * cos_3
    q_out2_14 = q_out2 + q_out2_13
    oq_base = pid_t * stride_oqt
    oq_base_15 = (out_q_ptr + oq_base)
    oq_base_16 = pid_h * stride_oqh
    oq_base_17 = (oq_base_15 + oq_base_16)
    v0 = tl.broadcast_to(oq_base_17, (8, 32))
    v1 = (v0 + mCols_oqt)
    tl.store(v1, q_out1_12)
    v2 = (v0 + idx_odd_oqt)
    tl.store(v2, q_out2_14)
    k_base = pid_t * stride_kt
    k_base_18 = (key_ptr + k_base)
    k1 = tl.broadcast_to(k_base_18, (8, 32))
    k1_19 = (k1 + mCols_kt)
    k1_20 = tl.load(k1_19)
    k2 = (k1 + idx_odd_kt)
    k2_21 = tl.load(k2)
    k_out1 = k1_20 * cos_3
    k_out1_22 = k2_21 * sin_4
    k_out1_23 = k_out1 - k_out1_22
    k_out2 = k1_20 * sin_4
    k_out2_24 = k2_21 * cos_3
    k_out2_25 = k_out2 + k_out2_24
    ok_base = pid_t * stride_okt
    ok_base_26 = (out_k_ptr + ok_base)
    v3 = tl.broadcast_to(ok_base_26, (8, 32))
    v4 = (v3 + mCols_okt)
    tl.store(v4, k_out1_23)
    v5 = (v3 + idx_odd_okt)
    tl.store(v5, k_out2_25)
    return
