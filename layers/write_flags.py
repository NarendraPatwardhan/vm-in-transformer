"""Construct weights for Layer 7: SP_FLAG and PC_FLAG updates.

For each flag, we need to:
1. Clear the old flag (subtract 1 from the column that currently has it)
2. Set the new flag (add 1 to the column pointed to by NEW_SP_PTR/NEW_PC_PTR)

Uses the same dual-dot-product matching:
  h = ReLU(dot(pos_enc, pe_c) + dot(ptr, pe_c) - 2*N_POS_BITS + 0.5)
  → 0.5 when both match, 0 otherwise.

Scale by ±2 in W2 to get ±1 delta on the flag dimension.
"""

import torch
from transformer.config import (
    D_MODEL, N_POS_BITS,
    DIM_POS_ENC,
    DIM_SP_FLAG, DIM_PC_FLAG,
    DIM_SP_PTR, DIM_NEW_SP_PTR,
    DIM_PC_PTR, DIM_NEW_PC_PTR,
    STACK_OFFSET, PROGRAM_OFFSET,
    N_STACK, N_PROGRAM,
)
from transformer.encoding import binary_pos_encoding


def make_write_flags_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build MLP weights for Layer 7: flag updates.

    SP_FLAG positions: sentinel (STACK_OFFSET-1) + stack columns (STACK_OFFSET..+15) = 17
    PC_FLAG positions: program columns (PROGRAM_OFFSET..+31) = 32

    For each position: 1 clear unit + 1 set unit = 2 units
    Total: 17*2 (SP) + 32*2 (PC) = 98 hidden units.
    """
    sp_positions = [STACK_OFFSET - 1] + [STACK_OFFSET + i for i in range(N_STACK)]  # 17
    pc_positions = [PROGRAM_OFFSET + i for i in range(N_PROGRAM)]  # 32

    hidden = len(sp_positions) * 2 + len(pc_positions) * 2  # 98
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    h = 0

    # ── SP_FLAG updates ──
    for c in sp_positions:
        pe_c = binary_pos_encoding(c)

        # Clear old: fires when pos_enc=pe_c AND SP_PTR=pe_c (I am the old SP)
        for b in range(N_POS_BITS):
            W1[h, DIM_POS_ENC + b] = pe_c[b]
            W1[h, DIM_SP_PTR + b] = pe_c[b]
        b1[h] = -2.0 * N_POS_BITS + 0.5  # threshold: need sum = 14
        W2[DIM_SP_FLAG, h] = -2.0  # subtract 1 (0.5 * -2)
        h += 1

        # Set new: fires when pos_enc=pe_c AND NEW_SP_PTR=pe_c (I am the new SP)
        for b in range(N_POS_BITS):
            W1[h, DIM_POS_ENC + b] = pe_c[b]
            W1[h, DIM_NEW_SP_PTR + b] = pe_c[b]
        b1[h] = -2.0 * N_POS_BITS + 0.5
        W2[DIM_SP_FLAG, h] = 2.0  # add 1 (0.5 * 2)
        h += 1

    # ── PC_FLAG updates ──
    for c in pc_positions:
        pe_c = binary_pos_encoding(c)

        # Clear old: fires when pos_enc=pe_c AND PC_PTR=pe_c
        for b in range(N_POS_BITS):
            W1[h, DIM_POS_ENC + b] = pe_c[b]
            W1[h, DIM_PC_PTR + b] = pe_c[b]
        b1[h] = -2.0 * N_POS_BITS + 0.5
        W2[DIM_PC_FLAG, h] = -2.0
        h += 1

        # Set new: fires when pos_enc=pe_c AND NEW_PC_PTR=pe_c
        for b in range(N_POS_BITS):
            W1[h, DIM_POS_ENC + b] = pe_c[b]
            W1[h, DIM_NEW_PC_PTR + b] = pe_c[b]
        b1[h] = -2.0 * N_POS_BITS + 0.5
        W2[DIM_PC_FLAG, h] = 2.0
        h += 1

    assert h == hidden, f"Expected {hidden} hidden units, got {h}"
    return W1, b1, W2, b2
