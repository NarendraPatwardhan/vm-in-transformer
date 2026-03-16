"""ReLU-based arithmetic circuits for scalar operations.

Constructs weight matrices for single-layer ReLU MLPs that compute
addition, subtraction, and zero-testing on integer-valued inputs.
"""

import torch


def scalar_add_weights(d: int, idx_a: int, idx_b: int, idx_out: int,
                        hidden_dim: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct MLP weights that compute X[idx_out] = X[idx_a] + X[idx_b].

    Uses: a + b = ReLU(a+b) - ReLU(-a-b)

    Returns (W1, b1, W2, b2) for: output = W2 @ ReLU(W1 @ x + b1) + b2
    """
    W1 = torch.zeros(2, d, dtype=torch.float64)
    b1 = torch.zeros(2, dtype=torch.float64)
    W2 = torch.zeros(d, 2, dtype=torch.float64)
    b2 = torch.zeros(d, dtype=torch.float64)

    W1[0, idx_a] = 1.0
    W1[0, idx_b] = 1.0
    W1[1, idx_a] = -1.0
    W1[1, idx_b] = -1.0

    W2[idx_out, 0] = 1.0
    W2[idx_out, 1] = -1.0

    return W1, b1, W2, b2


def scalar_sub_weights(d: int, idx_a: int, idx_b: int, idx_out: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct MLP weights that compute X[idx_out] = X[idx_a] - X[idx_b].

    Uses: a - b = ReLU(a-b) - ReLU(b-a)
    """
    W1 = torch.zeros(2, d, dtype=torch.float64)
    b1 = torch.zeros(2, dtype=torch.float64)
    W2 = torch.zeros(d, 2, dtype=torch.float64)
    b2 = torch.zeros(d, dtype=torch.float64)

    W1[0, idx_a] = 1.0
    W1[0, idx_b] = -1.0
    W1[1, idx_a] = -1.0
    W1[1, idx_b] = 1.0

    W2[idx_out, 0] = 1.0
    W2[idx_out, 1] = -1.0

    return W1, b1, W2, b2


def scalar_zero_test_weights(d: int, idx_input: int, idx_out: int,
                              large_val: float = 100.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct MLP weights that compute X[idx_out] = 1.0 if X[idx_input] == 0, else 0.0.

    For integer inputs, uses the triangular bump:
      is_zero(x) = ReLU(x+1) - 2*ReLU(x) + ReLU(x-1)

    This equals 1 when x=0 and 0 for any other integer. Works for both
    positive and negative integers. Requires 3 hidden units.
    """
    W1 = torch.zeros(3, d, dtype=torch.float64)
    b1 = torch.zeros(3, dtype=torch.float64)
    W2 = torch.zeros(d, 3, dtype=torch.float64)
    b2 = torch.zeros(d, dtype=torch.float64)

    # h0 = ReLU(x + 1)
    W1[0, idx_input] = 1.0
    b1[0] = 1.0
    # h1 = ReLU(x)
    W1[1, idx_input] = 1.0
    # h2 = ReLU(x - 1)
    W1[2, idx_input] = 1.0
    b1[2] = -1.0

    # output = h0 - 2*h1 + h2
    W2[idx_out, 0] = 1.0
    W2[idx_out, 1] = -2.0
    W2[idx_out, 2] = 1.0

    return W1, b1, W2, b2


def apply_mlp(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
              W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Apply MLP: W2 @ ReLU(W1 @ x + b1) + b2 (no residual)."""
    h = torch.relu(W1 @ x + b1)
    return W2 @ h + b2
