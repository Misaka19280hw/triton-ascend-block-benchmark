"""Reconstructed from merged.ttir for gc102.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 7a885345fd9c7914e1e71215b770e32d1df87378ea5714b0209e7576e2beb2e9
"""
import triton
import triton.language as tl


@triton.jit
def fused_recurrent_rwkv4_forward_kernel(
    w_ptr,
    w_s_c,
    u_ptr,
    u_s_c,
    k_ptr,
    k_s_b,
    k_s_t,
    k_s_c,
    v_ptr,
    v_s_b,
    v_s_t,
    v_s_c,
    state_ptr,
    state_s_b,
    state_s_abe,
    state_s_c,
    wkv_ptr,
    wkv_s_b,
    wkv_s_t,
    wkv_s_c,
    state_out_ptr,
    state_out_s_b,
    state_out_s_abe,
    state_out_s_t,
    state_out_s_c,
    chans,
    tsz,
    BLOCK_SIZE_C: tl.constexpr,
):
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    c2_i32 = tl.full((), 2, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    b_idx = lp1 + lpOffsets
    c_idx = tl.program_id(1)
    cs = c_idx * c128_i32
    cs_0 = tl.arange(0, 128)
    cs_1 = tl.broadcast_to(cs, (128,))
    cs_2 = cs_1 + cs_0
    cmask = tl.broadcast_to(chans, (128,))
    cmask_3 = cs_2 < cmask
    lp2 = tl.broadcast_to(k_s_b, (8,))
    k_ptr_4 = b_idx * lp2
    lp3 = tl.broadcast_to(k_ptr, (8,))
    k_ptr_5 = (lp3 + k_ptr_4)
    lp4 = tl.broadcast_to(v_s_b, (8,))
    v_ptr_6 = b_idx * lp4
    lp5 = tl.broadcast_to(v_ptr, (8,))
    v_ptr_7 = (lp5 + v_ptr_6)
    lp6 = tl.broadcast_to(state_s_b, (8,))
    alpha_ptr = b_idx * lp6
    lp7 = tl.broadcast_to(state_ptr, (8,))
    alpha_ptr_8 = (lp7 + alpha_ptr)
    lp8 = tl.broadcast_to(state_s_abe, (8,))
    beta_ptr = (alpha_ptr_8 + lp8)
    eps_ptr = state_s_abe * c2_i32
    lp9 = tl.broadcast_to(eps_ptr, (8,))
    eps_ptr_9 = (alpha_ptr_8 + lp9)
    lp10 = tl.broadcast_to(wkv_s_b, (8,))
    wkv_ptr_10 = b_idx * lp10
    lp11 = tl.broadcast_to(wkv_ptr, (8,))
    wkv_ptr_11 = (lp11 + wkv_ptr_10)
    lp12 = tl.broadcast_to(state_out_s_b, (8,))
    alpha_out_ptr = b_idx * lp12
    lp13 = tl.broadcast_to(state_out_ptr, (8,))
    alpha_out_ptr_12 = (lp13 + alpha_out_ptr)
    lp14 = tl.broadcast_to(state_out_s_abe, (8,))
    beta_out_ptr = (alpha_out_ptr_12 + lp14)
    eps_out_ptr = state_out_s_abe * c2_i32
    lp15 = tl.broadcast_to(eps_out_ptr, (8,))
    eps_out_ptr_13 = (alpha_out_ptr_12 + lp15)
    lp16 = tl.expand_dims(alpha_ptr_8, 1)
    alpha = tl.broadcast_to(lp16, (8, 128))
    lp18 = tl.expand_dims(cs_2, 0)
    lp17 = tl.broadcast_to(lp18, (8, 128))
    alpha_14 = (alpha + lp17)
    lp20 = tl.expand_dims(cmask_3, 0)
    lp19 = tl.broadcast_to(lp20, (8, 128))
    lp22 = tl.expand_dims(cst, 0)
    lp21 = tl.broadcast_to(lp22, (8, 128))
    alpha_15 = tl.load(alpha_14, mask=lp19, other=lp21)
    lp23 = tl.expand_dims(beta_ptr, 1)
    beta = tl.broadcast_to(lp23, (8, 128))
    lp25 = tl.expand_dims(cs_2, 0)
    lp24 = tl.broadcast_to(lp25, (8, 128))
    beta_16 = (beta + lp24)
    lp27 = tl.expand_dims(cmask_3, 0)
    lp26 = tl.broadcast_to(lp27, (8, 128))
    lp29 = tl.expand_dims(cst, 0)
    lp28 = tl.broadcast_to(lp29, (8, 128))
    beta_17 = tl.load(beta_16, mask=lp26, other=lp28)
    lp30 = tl.expand_dims(eps_ptr_9, 1)
    eps = tl.broadcast_to(lp30, (8, 128))
    lp32 = tl.expand_dims(cs_2, 0)
    lp31 = tl.broadcast_to(lp32, (8, 128))
    eps_18 = (eps + lp31)
    lp34 = tl.expand_dims(cmask_3, 0)
    lp33 = tl.broadcast_to(lp34, (8, 128))
    lp36 = tl.expand_dims(cst, 0)
    lp35 = tl.broadcast_to(lp36, (8, 128))
    eps_19 = tl.load(eps_18, mask=lp33, other=lp35)
    w = tl.broadcast_to(w_ptr, (128,))
    w_20 = (w + cs_2)
    w_21 = tl.load(w_20, mask=cmask_3, other=cst)
    u = tl.broadcast_to(u_ptr, (128,))
    u_22 = (u + cs_2)
    u_23 = tl.load(u_22, mask=cmask_3, other=cst)
    alpha_25, beta_26, eps_27 = alpha_15, beta_17, eps_19
    for t in tl.range(c0_i32, tsz, c1_i32):
        kt = t * k_s_t
        lp37 = tl.broadcast_to(kt, (8,))
        kt_28 = (k_ptr_5 + lp37)
        lp38 = tl.expand_dims(kt_28, 1)
        kt_29 = tl.broadcast_to(lp38, (8, 128))
        lp40 = tl.expand_dims(cs_2, 0)
        lp39 = tl.broadcast_to(lp40, (8, 128))
        kt_30 = (kt_29 + lp39)
        lp42 = tl.expand_dims(cmask_3, 0)
        lp41 = tl.broadcast_to(lp42, (8, 128))
        lp44 = tl.expand_dims(cst, 0)
        lp43 = tl.broadcast_to(lp44, (8, 128))
        kt_31 = tl.load(kt_30, mask=lp41, other=lp43)
        vt = t * v_s_t
        lp45 = tl.broadcast_to(vt, (8,))
        vt_32 = (v_ptr_7 + lp45)
        lp46 = tl.expand_dims(vt_32, 1)
        vt_33 = tl.broadcast_to(lp46, (8, 128))
        lp48 = tl.expand_dims(cs_2, 0)
        lp47 = tl.broadcast_to(lp48, (8, 128))
        vt_34 = (vt_33 + lp47)
        lp50 = tl.expand_dims(cmask_3, 0)
        lp49 = tl.broadcast_to(lp50, (8, 128))
        lp52 = tl.expand_dims(cst, 0)
        lp51 = tl.broadcast_to(lp52, (8, 128))
        vt_35 = tl.load(vt_34, mask=lp49, other=lp51)
        lp54 = tl.expand_dims(u_23, 0)
        lp53 = tl.broadcast_to(lp54, (8, 128))
        ukt = lp53 + kt_31
        tau = tl.maximum(ukt, eps_27)
        e1a = eps_27 - tau
        e1a_36 = tl.exp(e1a)
        e2a = ukt - tau
        e2a_37 = tl.exp(e2a)
        wkv = e1a_36 * alpha_25
        wkv_38 = e2a_37 * vt_35
        wkv_39 = wkv + wkv_38
        wkv_40 = e1a_36 * beta_26
        wkv_41 = wkv_40 + e2a_37
        wkv_42 = wkv_39 / wkv_41
        v0 = t * wkv_s_t
        lp55 = tl.broadcast_to(v0, (8,))
        v1 = (wkv_ptr_11 + lp55)
        lp56 = tl.expand_dims(v1, 1)
        v2 = tl.broadcast_to(lp56, (8, 128))
        lp58 = tl.expand_dims(cs_2, 0)
        lp57 = tl.broadcast_to(lp58, (8, 128))
        v3 = (v2 + lp57)
        lp60 = tl.expand_dims(cmask_3, 0)
        lp59 = tl.broadcast_to(lp60, (8, 128))
        tl.store(v3, wkv_42, mask=lp59)
        lp62 = tl.expand_dims(w_21, 0)
        lp61 = tl.broadcast_to(lp62, (8, 128))
        w_eps = lp61 + eps_27
        eps_43 = tl.maximum(w_eps, kt_31)
        e1b = w_eps - eps_43
        e1b_44 = tl.exp(e1b)
        e2b = kt_31 - eps_43
        e2b_45 = tl.exp(e2b)
        alpha_46 = e1b_44 * alpha_25
        alpha_47 = e2b_45 * vt_35
        alpha_48 = alpha_46 + alpha_47
        beta_49 = e1b_44 * beta_26
        beta_50 = beta_49 + e2b_45
        v4 = t * state_out_s_t
        lp63 = tl.broadcast_to(v4, (8,))
        v5 = (alpha_out_ptr_12 + lp63)
        lp64 = tl.expand_dims(v5, 1)
        v6 = tl.broadcast_to(lp64, (8, 128))
        lp66 = tl.expand_dims(cs_2, 0)
        lp65 = tl.broadcast_to(lp66, (8, 128))
        v7 = (v6 + lp65)
        lp68 = tl.expand_dims(cmask_3, 0)
        lp67 = tl.broadcast_to(lp68, (8, 128))
        tl.store(v7, alpha_48, mask=lp67)
        lp69 = tl.broadcast_to(v4, (8,))
        v8 = (beta_out_ptr + lp69)
        lp70 = tl.expand_dims(v8, 1)
        v9 = tl.broadcast_to(lp70, (8, 128))
        lp72 = tl.expand_dims(cs_2, 0)
        lp71 = tl.broadcast_to(lp72, (8, 128))
        v10 = (v9 + lp71)
        lp74 = tl.expand_dims(cmask_3, 0)
        lp73 = tl.broadcast_to(lp74, (8, 128))
        tl.store(v10, beta_50, mask=lp73)
        lp75 = tl.broadcast_to(v4, (8,))
        v11 = (eps_out_ptr_13 + lp75)
        lp76 = tl.expand_dims(v11, 1)
        v12 = tl.broadcast_to(lp76, (8, 128))
        lp78 = tl.expand_dims(cs_2, 0)
        lp77 = tl.broadcast_to(lp78, (8, 128))
        v13 = (v12 + lp77)
        lp80 = tl.expand_dims(cmask_3, 0)
        lp79 = tl.broadcast_to(lp80, (8, 128))
        tl.store(v13, eps_43, mask=lp79)
        alpha_25, beta_26, eps_27 = alpha_48, beta_50, eps_43
    eps_24_result0, eps_24_result1, eps_24_result2 = alpha_25, beta_26, eps_27
    return
