# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/group_norm.py (definition line 29)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
from triton.language.math import rsqrt
@triton.jit
def _group_norm_forward_kernel(
    Y_ptr,  # pointer to output, shape (n_rows, n_groups, hidden_size)
    Y_row_stride,  # stride of each row in output
    Y_col_stride,  # stride of each column in output
    X_ptr,  # pointer to input, shape (n_rows, n_groups, hidden_size)
    X_row_stride,  # stride of each row in input
    X_col_stride,  # stride of each column in input
    Mean_ptr,  # pointer to mean, shape (n_rows, n_groups)
    Mean_row_stride,  # stride of each row in mean
    Mean_col_stride,  # stride of each column in mean
    RSTD_ptr,  # pointer to rstd, shape (n_rows, n_groups)
    RSTD_row_stride,  # stride of each row in rstd
    RSTD_col_stride,  # stride of each column in rstd
    W_ptr,  # pointer to W
    B_ptr,  # pointer to B
    hidden_size,  # hidden size of X
    channels_per_group,  # the number of channels per group
    eps,
    num_groups,
    BLOCK_SIZE: tl.constexpr,
):
    """
    References:
    https://nn.labml.ai/normalization/group_norm/index.html
    """
    batch_idx = tl.program_id(0)
    for group_idx in range(num_groups):
        X_offs = batch_idx * X_row_stride + group_idx * X_col_stride
        Y_offs = batch_idx * Y_row_stride + group_idx * Y_col_stride

        block_range = tl.arange(0, BLOCK_SIZE)

        # Compute mean and variance using the online algorithm
        s = 0.0
        squared_sum = 0.0
        for i in tl.range(0, hidden_size, BLOCK_SIZE):
            hidden_size_offsets = i + block_range
            mask = hidden_size_offsets < hidden_size
            X = tl.load(X_ptr + X_offs + hidden_size_offsets, mask=mask, other=0.0)
            s += tl.sum(X)
            # X**2
            squared_sum += tl.sum(X * X)

        m = s / hidden_size

        # variance = E[X**2] - E[X]**2
        variance = (squared_sum / hidden_size) - (m * m)

        # 1/std
        rstd = rsqrt(variance + eps)

        # Normalize
        hidden_size_per_channel = hidden_size // channels_per_group
        for channel_idx in tl.range(group_idx * channels_per_group, (group_idx + 1) * channels_per_group):
            W = tl.load(W_ptr + channel_idx)
            B = tl.load(B_ptr + channel_idx)
            # Calculate channel offset within the group
            channel_offset = (channel_idx - group_idx * channels_per_group) * hidden_size_per_channel
            for i in tl.range(0, hidden_size_per_channel, BLOCK_SIZE):
                hidden_size_offsets = i + block_range
                mask = hidden_size_offsets < hidden_size_per_channel
                X = tl.load(X_ptr + X_offs + channel_offset + hidden_size_offsets, mask=mask, other=m)
                Y = (X - m) * rstd * W + B
                tl.store(Y_ptr + Y_offs + channel_offset + hidden_size_offsets, Y, mask=mask)

        tl.store(Mean_ptr + batch_idx * Mean_row_stride + group_idx * Mean_col_stride, m)
        tl.store(RSTD_ptr + batch_idx * RSTD_row_stride + group_idx * RSTD_col_stride, rstd)
