"""Single transformer layer: attention + MLP."""

import torch
from transformer.attention import MultiHeadAttention
from transformer.mlp import CompiledMLP


class TransformerLayer:
    """One transformer layer: multi-head attention followed by MLP, both with residuals."""

    def __init__(self, attention: MultiHeadAttention | None = None,
                 mlp: CompiledMLP | None = None):
        self.attention = attention
        self.mlp = mlp

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.attention is not None:
            X = self.attention.forward(X)
        if self.mlp is not None:
            X = self.mlp.forward(X)
        return X
