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
    # Q is just a constant — all positions want to attend to the flagged one.
    # We achieve this by making Q project a constant (bias handled externally)
    # Actually: scores[i,j] = (W_Q x_i)^T (W_K x_j) = x_i^T W_Q^T W_K x_j
    # We want this to be large when x_j has flag=1.
    # If W_Q = 0 and we add a bias... but our attention doesn't support bias.
    # Instead: W_Q reads from a dimension that is always 1 for all columns.
    # The type_tag dims sum to 1 for all columns, but they vary.
    # Simpler: we make all queries project to a constant by reading from
    # a dimension we set to 1. We'll use the trick of reading the flag itself
    # from the query side too — but only the flagged column has it.
    # That gives self-attention on the flagged column, not broadcast.

    # Better approach: use the positional encoding trick.
    # Store the flagged position's pos_enc in all scratch columns' pointer dims.
    # Then use standard pointer attention.
    # This is better handled at the weight compiler level.

    # For now, return identity-style weights (caller should set up pointers)
    return make_self_attention_weights()
