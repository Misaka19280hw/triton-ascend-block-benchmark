"""Reconstructed from merged.ttir for vl023_14336_8.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d07917c366a1e287fb05344dc838b11ee212dca16975379586073a2830d74d30
"""
import triton
import triton.language as tl


@triton.jit
def _build_final_chunk_indices_kernel(
    update_chunk_offsets_ptr,
    out_final_chunk_indices_ptr,
    num_seqs,
    BLOCK_SIZE: tl.constexpr,
):
    final_indices = tl.full((2048,), 0, tl.int32)
    cst = tl.full((2048,), 1, tl.int32)
    c256_i32 = tl.full((), 2048, tl.int32)
    pid = tl.program_id(0)
    offsets = pid * c256_i32
    offsets_0 = tl.arange(0, 2048)
    offsets_1 = tl.broadcast_to(offsets, (2048,))
    offsets_2 = offsets_1 + offsets_0
    mask = tl.broadcast_to(num_seqs, (2048,))
    mask_3 = offsets_2 < mask
    final_indices_4 = tl.broadcast_to(update_chunk_offsets_ptr, (2048,))
    final_indices_5 = (final_indices_4 + offsets_2)
    final_indices_6 = (final_indices_5 + cst)
    final_indices_7 = tl.load(final_indices_6, mask=mask_3, other=final_indices)
    final_indices_8 = final_indices_7 - cst
    v0 = tl.broadcast_to(out_final_chunk_indices_ptr, (2048,))
    v1 = (v0 + offsets_2)
    tl.store(v1, final_indices_8, mask=mask_3)
    return
