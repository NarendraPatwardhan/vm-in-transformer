"""Tests for position-selective attention."""

import torch
from transformer.attention import HullKVAttention
from transformer.encoding import binary_pos_encoding
from transformer.config import (
    D_MODEL, SEQ_LEN, DIM_POS_ENC, N_POS_BITS, DIM_VALUE,
    DIM_PC_PTR, TEMPERATURE,
)
from compiler.hull_addressing import make_position_selector_weights, make_self_attention_weights


def _make_test_matrix() -> torch.Tensor:
    """Create a test matrix with positional encodings and distinct values."""
    X = torch.zeros(D_MODEL, SEQ_LEN, dtype=torch.float64)
    for col in range(SEQ_LEN):
        pe = binary_pos_encoding(col)
        X[DIM_POS_ENC:DIM_POS_ENC + N_POS_BITS, col] = torch.tensor(pe, dtype=torch.float64)
        X[DIM_VALUE, col] = float(col)
    return X


def test_self_attention_identity():
    """Each position should attend to itself with self-attention weights."""
    W_K, W_Q = make_self_attention_weights()

    W_V = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V[DIM_VALUE, DIM_VALUE] = 1.0

    attn = HullKVAttention(W_K, W_Q, W_V)
    X = _make_test_matrix()
    out = attn.forward(X)

    for i in range(SEQ_LEN):
        assert abs(out[DIM_VALUE, i].item() - float(i)) < 0.1, \
            f"Position {i}: expected {i}, got {out[DIM_VALUE, i].item():.3f}"


def test_pointer_attention():
    """A pointer stored in scratch_ptr dims should attend to the pointed-to position."""
    X = _make_test_matrix()

    # Store pointer to position 42 in column 0's scratch_ptr dims
    target_pos = 42
    target_pe = binary_pos_encoding(target_pos)
    X[DIM_PC_PTR:DIM_PC_PTR + N_POS_BITS, 0] = torch.tensor(
        target_pe, dtype=torch.float64
    )

    pointer_dims = list(range(DIM_PC_PTR, DIM_PC_PTR + N_POS_BITS))
    W_K, W_Q = make_position_selector_weights(pointer_dims)

    W_V = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V[DIM_VALUE, DIM_VALUE] = 1.0

    attn = HullKVAttention(W_K, W_Q, W_V)
    out = attn.forward(X)

    # Column 0 should output value from position 42
    assert abs(out[DIM_VALUE, 0].item() - 42.0) < 0.5, \
        f"Expected 42, got {out[DIM_VALUE, 0].item():.3f}"


def test_multiple_targets():
    """Test pointer attention for several different target positions."""
    pointer_dims = list(range(DIM_PC_PTR, DIM_PC_PTR + N_POS_BITS))
    W_K, W_Q = make_position_selector_weights(pointer_dims)
    W_V = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V[DIM_VALUE, DIM_VALUE] = 1.0

    for target in [0, 1, 10, 33, 50, 67]:
        X = _make_test_matrix()
        target_pe = binary_pos_encoding(target)
        X[DIM_PC_PTR:DIM_PC_PTR + N_POS_BITS, 0] = torch.tensor(
            target_pe, dtype=torch.float64
        )

        attn = HullKVAttention(W_K, W_Q, W_V)
        out = attn.forward(X)
        assert abs(out[DIM_VALUE, 0].item() - float(target)) < 0.5, \
            f"Target {target}: expected {target}, got {out[DIM_VALUE, 0].item():.3f}"
