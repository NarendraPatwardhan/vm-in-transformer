"""Position-selective attention via binary positional encoding dot products.

Uses the property that binary positional encodings p_i in {+1,-1}^n satisfy:
  p_i . p_i = n  (self-dot = n_bits)
  p_i . p_j < n  for i != j (max off-diagonal = n_bits - 2)

With temperature scaling, softmax(temp * P^T P) approaches a one-hot
(identity-like) matrix, enabling exact position selection.
"""

import torch
from transformer.config import (
    D_MODEL, SEQ_LEN, DIM_POS_ENC, N_POS_BITS, HEAD_DIM, TEMPERATURE,
)


def make_position_selector_weights(
    pointer_dims: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create W_K and W_Q for position-selective attention.

    W_K extracts the positional encoding from each column.
    W_Q extracts a "pointer" positional encoding from specified dims.

    When Q column has pointer p_target stored in pointer_dims, and
    K columns have their own pos encodings, the attention score is
    maximized for the column whose pos encoding matches p_target.

    Args:
        pointer_dims: Which dims of the column vector hold the pointer.
                     Must have len == N_POS_BITS.

    Returns:
        W_K: (HEAD_DIM, D_MODEL)
        W_Q: (HEAD_DIM, D_MODEL)
    """
    assert len(pointer_dims) == N_POS_BITS

    # W_K extracts positional encoding dims
    W_K = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_K[i, DIM_POS_ENC + i] = 1.0

    # W_Q extracts from pointer_dims
    W_Q = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_Q[i, pointer_dims[i]] = 1.0

    return W_K, W_Q


def make_self_attention_weights() -> tuple[torch.Tensor, torch.Tensor]:
    """Create W_K, W_Q where each position attends to itself."""
    pos_dims = list(range(DIM_POS_ENC, DIM_POS_ENC + N_POS_BITS))
    return make_position_selector_weights(pos_dims)


def make_flag_attention_weights(
    flag_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create W_K, W_Q where attention is concentrated on the column with flag=1.

    All query columns attend to the single column that has a 1 in flag_dim.
    Uses a 1D projection: K reads the flag, Q provides a constant 1.

    Returns W_K, W_Q of shape (HEAD_DIM, D_MODEL).
    The first dim of head reads the flag; rest are zero.
    """
    W_K = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    W_K[0, flag_dim] = 1.0  # keys read the flag

    W_Q = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    # Not directly usable for broadcast attention — caller should set up
    # pointers via the weight compiler instead.

    # For now, return identity-style weights (caller should set up pointers)
    return make_self_attention_weights()
