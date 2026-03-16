"""Tests for ReLU arithmetic circuits."""

import torch
from compiler.arithmetic import (
    scalar_add_weights, scalar_sub_weights, scalar_zero_test_weights, apply_mlp,
)
from transformer.config import D_MODEL


def test_scalar_add():
    """Test addition circuit for various integer pairs."""
    W1, b1, W2, b2 = scalar_add_weights(D_MODEL, idx_a=0, idx_b=1, idx_out=2)
    for a in range(-10, 11):
        for b in range(-10, 11):
            x = torch.zeros(D_MODEL, dtype=torch.float64)
            x[0] = float(a)
            x[1] = float(b)
            out = apply_mlp(x, W1, b1, W2, b2)
            assert abs(out[2].item() - (a + b)) < 1e-10, \
                f"{a} + {b}: expected {a+b}, got {out[2].item()}"


def test_scalar_sub():
    """Test subtraction circuit for various integer pairs."""
    W1, b1, W2, b2 = scalar_sub_weights(D_MODEL, idx_a=0, idx_b=1, idx_out=2)
    for a in range(-10, 11):
        for b in range(-10, 11):
            x = torch.zeros(D_MODEL, dtype=torch.float64)
            x[0] = float(a)
            x[1] = float(b)
            out = apply_mlp(x, W1, b1, W2, b2)
            assert abs(out[2].item() - (a - b)) < 1e-10, \
                f"{a} - {b}: expected {a-b}, got {out[2].item()}"


def test_zero_test():
    """Test zero-test circuit: should output 1 for input=0, 0 for nonzero integers."""
    W1, b1, W2, b2 = scalar_zero_test_weights(D_MODEL, idx_input=0, idx_out=1)
    for val in range(-20, 21):
        x = torch.zeros(D_MODEL, dtype=torch.float64)
        x[0] = float(val)
        out = apply_mlp(x, W1, b1, W2, b2)
        expected = 1.0 if val == 0 else 0.0
        assert abs(out[1].item() - expected) < 1e-10, \
            f"is_zero({val}): expected {expected}, got {out[1].item()}"
