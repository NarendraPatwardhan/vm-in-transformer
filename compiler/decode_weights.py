"""Construct weights for Layer 1: Instruction Decode.

MLP that maps the 4-bit fetched opcode (in DIM_FETCHED_OPCODE) to an 11-dim
one-hot vector (in DIM_INSTR_FLAGS).

Fetched opcode is in +1/-1 binary. Each opcode value 0..10 maps to one flag.

For each opcode value v (0..10):
  The 4-bit pattern p_v = encode_opcode(v) is a vector of +1/-1.
  We need: if fetched_opcode == p_v, then instr_flags[v] = 1, else 0.

  dot(fetched, p_v) = 4 if match, < 4 if mismatch (max mismatch = 2).

  So: flag_v = ReLU(dot(fetched, p_v) - 3)
    match:    ReLU(4 - 3) = 1  ✓
    mismatch: ReLU(2 - 3) = 0  ✓  (worst case dot = 2)
    mismatch: ReLU(0 - 3) = 0  ✓
    mismatch: ReLU(-2 - 3) = 0 ✓
    mismatch: ReLU(-4 - 3) = 0 ✓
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

    Hidden dim = N_INSTR_FLAGS (11).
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
