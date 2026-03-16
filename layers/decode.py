"""Construct weights for Layer 1: Instruction Decode.

MLP that maps the 4-bit fetched opcode (in DIM_FETCHED_OPCODE) to a 16-dim
one-hot vector (in DIM_INSTR_FLAGS).

For each opcode value v (0x00..0x0F):
  dot(fetched, p_v) = 4 if match, <= 2 if mismatch.
  flag_v = ReLU(dot(fetched, p_v) - 3) = 1 if match, 0 otherwise.
"""

import torch
from vm.isa import Opcode, encode_opcode
from transformer.config import (
    D_MODEL, N_OPCODE_BITS, N_INSTR_FLAGS,
    DIM_FETCHED_OPCODE, DIM_INSTR_FLAGS,
)


def make_decode_weights() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build MLP weights for instruction decode.

    Returns (W1, b1, W2, b2) for: X_new = X + W2 @ ReLU(W1 @ X + b1) + b2

    Hidden dim = N_INSTR_FLAGS (16).
    Each hidden unit matches one opcode pattern.
    """
    hidden = N_INSTR_FLAGS
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    for v, op in enumerate(Opcode):
        pattern = encode_opcode(op)  # list of +1/-1, length N_OPCODE_BITS
        # Hidden unit v: dot(fetched_opcode, pattern) - 3
        for b_idx in range(N_OPCODE_BITS):
            W1[v, DIM_FETCHED_OPCODE + b_idx] = float(pattern[b_idx])
        b1[v] = -3.0  # threshold: need dot product > 3 to activate

        # Output: write to instruction flag v
        W2[DIM_INSTR_FLAGS + v, v] = 1.0

    return W1, b1, W2, b2
