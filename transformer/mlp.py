"""Compiled ReLU MLP layer."""

import torch


class CompiledMLP:
    """MLP with pre-set weights, applied column-wise with residual."""

    def __init__(self, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor):
        self.W1 = W1  # (hidden, d_model)
        self.b1 = b1  # (hidden,)
        self.W2 = W2  # (d_model, hidden)
        self.b2 = b2  # (d_model,)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Apply MLP with residual: X + W2 @ ReLU(W1 @ X + b1) + b2.

        Args:
            X: (d_model, seq_len)
        Returns:
            (d_model, seq_len)
        """
        # W1 @ X: (hidden, seq_len)
        # b1 broadcast: (hidden, 1)
        h = torch.relu(self.W1 @ X + self.b1.unsqueeze(1))
        # W2 @ h: (d_model, seq_len)
        # b2 broadcast: (d_model, 1)
        return X + self.W2 @ h + self.b2.unsqueeze(1)
