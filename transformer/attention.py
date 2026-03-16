"""2D HullKV attention layer."""

import torch
import torch.nn.functional as F
from transformer.config import TEMPERATURE


class HullKVAttention:
    """Single-head 2D attention with temperature-scaled softmax.

    Computes: Attn(X) = V @ X @ softmax((K @ X)^T @ (Q @ X) * temp)
    Applied per-column: for each query column, attend over all key columns.
    """

    def __init__(self, W_K: torch.Tensor, W_Q: torch.Tensor, W_V: torch.Tensor,
                 temperature: float = TEMPERATURE):
        self.W_K = W_K  # (head_dim, d_model)
        self.W_Q = W_Q  # (head_dim, d_model)
        self.W_V = W_V  # (d_model, d_model) or (d_out, d_model)
        self.temperature = temperature

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Apply attention.

        Args:
            X: (d_model, seq_len) input matrix
        Returns:
            output: (d_out, seq_len) attention output
        """
        K = self.W_K @ X  # (head_dim, seq_len)
        Q = self.W_Q @ X  # (head_dim, seq_len)

        # Attention scores: (seq_len, seq_len)
        # scores[i, j] = Q[:, i]^T @ K[:, j]
        scores = Q.T @ K * self.temperature  # (seq_len, seq_len)

        # Softmax over keys (dim=-1)
        attn = F.softmax(scores, dim=-1)  # (seq_len, seq_len)

        # Values
        V = self.W_V @ X  # (d_out, seq_len)

        # Output: weighted sum of values
        output = V @ attn.T  # (d_out, seq_len)
        return output


class MultiHeadAttention:
    """Multi-head attention with residual connection."""

    def __init__(self, heads: list[HullKVAttention],
                 W_O: torch.Tensor | None = None):
        """
        Args:
            heads: List of attention heads
            W_O: Output projection (d_model, d_model). If None, outputs are summed directly.
        """
        self.heads = heads
        self.W_O = W_O

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Apply multi-head attention with residual.

        Returns X + sum(head_outputs) or X + W_O @ concat(head_outputs)
        """
        head_outputs = [h.forward(X) for h in self.heads]

        if self.W_O is not None:
            combined = torch.cat(head_outputs, dim=0)
            return X + self.W_O @ combined
        else:
            result = X.clone()
            for ho in head_outputs:
                result = result + ho
            return result
