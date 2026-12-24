"""Reconstructed from merged.ttir for gc133.

Specialized to spec.json and physical grid (1, 32, 4).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e8c90b3b995bc842b2fbb3c974213bc48fd85305b9d1974962f6fd9b1d696696
"""
import triton
import triton.language as tl


@triton.jit
def packunpack_sequence_kernel(
    x,
    y,
    cu_seqlens,
    S,
    D,
    BD: tl.constexpr,
    PADDING_SIDE: tl.constexpr,
    PACK: tl.constexpr,
):
    cst = tl.full((256,), 0.000000e+00, tl.float32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    v0 = tl.program_id(0)
    phys = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = (cu_seqlens + v2)
    v4 = tl.load(v3)
    v5 = (v3 + c1_i32)
    v6 = tl.load(v5)
    T = v6 - v4
    NP = S.to(tl.int64)
    NP_0 = NP - T
    extent = tl.full((), 16, tl.int32)
    base = phys * extent
    zero = tl.full((), 0, tl.int32)
    one = tl.full((), 1, tl.int32)
    off0 = tl.full((), 0, tl.int32)
    id0 = base + off0
    long0 = id0.to(tl.int64)
    invalid0 = long0 < NP_0
    off1 = tl.full((), 1, tl.int32)
    id1 = base + off1
    long1 = id1.to(tl.int64)
    invalid1 = long1 < NP_0
    any1 = invalid0 | invalid1
    off2 = tl.full((), 2, tl.int32)
    id2 = base + off2
    long2 = id2.to(tl.int64)
    invalid2 = long2 < NP_0
    any2 = any1 | invalid2
    off3 = tl.full((), 3, tl.int32)
    id3 = base + off3
    long3 = id3.to(tl.int64)
    invalid3 = long3 < NP_0
    any3 = any2 | invalid3
    off4 = tl.full((), 4, tl.int32)
    id4 = base + off4
    long4 = id4.to(tl.int64)
    invalid4 = long4 < NP_0
    any4 = any3 | invalid4
    off5 = tl.full((), 5, tl.int32)
    id5 = base + off5
    long5 = id5.to(tl.int64)
    invalid5 = long5 < NP_0
    any5 = any4 | invalid5
    off6 = tl.full((), 6, tl.int32)
    id6 = base + off6
    long6 = id6.to(tl.int64)
    invalid6 = long6 < NP_0
    any6 = any5 | invalid6
    off7 = tl.full((), 7, tl.int32)
    id7 = base + off7
    long7 = id7.to(tl.int64)
    invalid7 = long7 < NP_0
    any7 = any6 | invalid7
    off8 = tl.full((), 8, tl.int32)
    id8 = base + off8
    long8 = id8.to(tl.int64)
    invalid8 = long8 < NP_0
    any8 = any7 | invalid8
    off9 = tl.full((), 9, tl.int32)
    id9 = base + off9
    long9 = id9.to(tl.int64)
    invalid9 = long9 < NP_0
    any9 = any8 | invalid9
    off10 = tl.full((), 10, tl.int32)
    id10 = base + off10
    long10 = id10.to(tl.int64)
    invalid10 = long10 < NP_0
    any10 = any9 | invalid10
    off11 = tl.full((), 11, tl.int32)
    id11 = base + off11
    long11 = id11.to(tl.int64)
    invalid11 = long11 < NP_0
    any11 = any10 | invalid11
    off12 = tl.full((), 12, tl.int32)
    id12 = base + off12
    long12 = id12.to(tl.int64)
    invalid12 = long12 < NP_0
    any12 = any11 | invalid12
    off13 = tl.full((), 13, tl.int32)
    id13 = base + off13
    long13 = id13.to(tl.int64)
    invalid13 = long13 < NP_0
    any13 = any12 | invalid13
    off14 = tl.full((), 14, tl.int32)
    id14 = base + off14
    long14 = id14.to(tl.int64)
    invalid14 = long14 < NP_0
    any14 = any13 | invalid14
    off15 = tl.full((), 15, tl.int32)
    id15 = base + off15
    long15 = id15.to(tl.int64)
    invalid15 = long15 < NP_0
    any15 = any14 | invalid15
    if any15:
        subwidth = tl.full((), 4, tl.int32)
        for firstRow in tl.range(zero, extent, subwidth):
            subbase = base + firstRow
            tile_off0 = tl.full((), 0, tl.int32)
            tile_id0 = subbase + tile_off0
            tile_long0 = tile_id0.to(tl.int64)
            tile_invalid0 = tile_long0 < NP_0
            tile_off1 = tl.full((), 1, tl.int32)
            tile_id1 = subbase + tile_off1
            tile_long1 = tile_id1.to(tl.int64)
            tile_invalid1 = tile_long1 < NP_0
            tile_any1 = tile_invalid0 | tile_invalid1
            tile_off2 = tl.full((), 2, tl.int32)
            tile_id2 = subbase + tile_off2
            tile_long2 = tile_id2.to(tl.int64)
            tile_invalid2 = tile_long2 < NP_0
            tile_any2 = tile_any1 | tile_invalid2
            tile_off3 = tl.full((), 3, tl.int32)
            tile_id3 = subbase + tile_off3
            tile_long3 = tile_id3.to(tl.int64)
            tile_invalid3 = tile_long3 < NP_0
            tile_any3 = tile_any2 | tile_invalid3
            if tile_any3:
                for j in tl.range(zero, subwidth, one):
                    tile_1 = subbase + j
                    tile_7 = tile_1.to(tl.int64)
                    tile_8 = tile_7 < NP_0
                    if tile_8:
                        pass
                    else:
                        tile_i_t = tile_7 - NP_0
                        tile_i_t_1 = v4 + tile_i_t
                        tile_o_d = v0 * c256_i32
                        tile_o_d_2 = tl.arange(0, 256)
                        tile_o_d_3 = tl.broadcast_to(tile_o_d, (256,))
                        tile_o_d_4 = tile_o_d_3 + tile_o_d_2
                        tile_mask = tl.broadcast_to(D, (256,))
                        tile_mask_5 = tile_o_d_4 < tile_mask
                        tile_b_x = v2 * S
                        tile_b_x_6 = tile_b_x + tile_1
                        tile_b_x_7 = tile_b_x_6 * D
                        tile_b_x_8 = (x + tile_b_x_7)
                        tile_b_x_9 = tl.broadcast_to(tile_b_x_8, (256,))
                        tile_b_x_10 = (tile_b_x_9 + tile_o_d_4)
                        tile_b_x_11 = tl.load(tile_b_x_10, mask=tile_mask_5, other=cst)
                        tile_9 = D.to(tl.int64)
                        tile_10 = tile_i_t_1 * tile_9
                        tile_11 = (y + tile_10)
                        tile_12 = tl.broadcast_to(tile_11, (256,))
                        tile_13 = (tile_12 + tile_o_d_4)
                        tl.store(tile_13, tile_b_x_11, mask=tile_mask_5)
            else:
                tile_1__r1 = subbase + zero
                tile_7__r1 = tile_1__r1.to(tl.int64)
                tile_i_t__r1 = tile_7__r1 - NP_0
                tile_i_t_1__r1 = v4 + tile_i_t__r1
                tile_o_d__r1 = v0 * c256_i32
                tile_o_d_2__r1 = tl.arange(0, 256)
                tile_o_d_3__r1 = tl.broadcast_to(tile_o_d__r1, (256,))
                tile_o_d_4__r1 = tile_o_d_3__r1 + tile_o_d_2__r1
                tile_mask__r1 = tl.broadcast_to(D, (256,))
                tile_mask_5__r1 = tile_o_d_4__r1 < tile_mask__r1
                tile_lanes = tl.arange(0, 4)
                tile_stride = tl.broadcast_to(D, (4,))
                tile_delta = tile_lanes * tile_stride
                tile_deltas = tl.expand_dims(tile_delta, 1)
                tile_disp = tl.broadcast_to(tile_deltas, (4, 256))
                tile_col0 = tl.expand_dims(tile_o_d_4__r1, 0)
                tile_col = tl.broadcast_to(tile_col0, (4, 256))
                tile_valid0 = tl.expand_dims(tile_mask_5__r1, 0)
                tile_valid = tl.broadcast_to(tile_valid0, (4, 256))
                tile_zeroTile0 = tl.expand_dims(cst, 0)
                tile_zeroTile = tl.broadcast_to(tile_zeroTile0, (4, 256))
                tile_offs = tile_disp + tile_col
                tile_b_x__r1 = v2 * S
                tile_b_x_6__r1 = tile_b_x__r1 + tile_1__r1
                tile_b_x_7__r1 = tile_b_x_6__r1 * D
                tile_b_x_8__r1 = (x + tile_b_x_7__r1)
                tile_b_x_9__r1 = tl.broadcast_to(tile_b_x_8__r1, (4, 256))
                tile_b_x_10__r1 = (tile_b_x_9__r1 + tile_offs)
                tile_b_x_11__r1 = tl.load(tile_b_x_10__r1, mask=tile_valid, other=tile_zeroTile)
                tile_9__r1 = D.to(tl.int64)
                tile_10__r1 = tile_i_t_1__r1 * tile_9__r1
                tile_11__r1 = (y + tile_10__r1)
                tile_12__r1 = tl.broadcast_to(tile_11__r1, (4, 256))
                tile_13__r1 = (tile_12__r1 + tile_offs)
                tl.store(tile_13__r1, tile_b_x_11__r1, mask=tile_valid)
    else:
        v1 = base + zero
        v7 = v1.to(tl.int64)
        i_t = v7 - NP_0
        i_t_1 = v4 + i_t
        o_d = v0 * c256_i32
        o_d_2 = tl.arange(0, 256)
        o_d_3 = tl.broadcast_to(o_d, (256,))
        o_d_4 = o_d_3 + o_d_2
        mask = tl.broadcast_to(D, (256,))
        mask_5 = o_d_4 < mask
        lanes = tl.arange(0, 16)
        stride = tl.broadcast_to(D, (16,))
        delta = lanes * stride
        deltas = tl.expand_dims(delta, 1)
        disp = tl.broadcast_to(deltas, (16, 256))
        col0 = tl.expand_dims(o_d_4, 0)
        col = tl.broadcast_to(col0, (16, 256))
        valid0 = tl.expand_dims(mask_5, 0)
        valid = tl.broadcast_to(valid0, (16, 256))
        zeroTile0 = tl.expand_dims(cst, 0)
        zeroTile = tl.broadcast_to(zeroTile0, (16, 256))
        offs = disp + col
        b_x = v2 * S
        b_x_6 = b_x + v1
        b_x_7 = b_x_6 * D
        b_x_8 = (x + b_x_7)
        b_x_9 = tl.broadcast_to(b_x_8, (16, 256))
        b_x_10 = (b_x_9 + offs)
        b_x_11 = tl.load(b_x_10, mask=valid, other=zeroTile)
        v9 = D.to(tl.int64)
        v10 = i_t_1 * v9
        v11 = (y + v10)
        v12 = tl.broadcast_to(v11, (16, 256))
        v13 = (v12 + offs)
        tl.store(v13, b_x_11, mask=valid)
    return
