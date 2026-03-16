"""Construct weights for Layer 0: Instruction Fetch.

Attention pattern: ALL columns attend to the single column with PC_FLAG=1.
Values copied: pos_enc → DIM_PC_PTR, opcode → DIM_FETCHED_OPCODE,
               operand → DIM_FETCHED_OPERAND.

Strategy for "all attend to flagged column":
  K[0] = large * PC_FLAG  (only PC column has nonzero key)
  Q[0] = constant > 0 for all columns (read sum of type_tag which is always 1)
  score[i, PC_col] = Q[0,i] * K[0,PC_col] = constant * large >> 0
  After softmax: all attention concentrates on PC column.
"""

import torch
from transformer.config import (
    D_MODEL, HEAD_DIM, N_POS_BITS,
    DIM_VALUE, DIM_TYPE, N_TYPE, DIM_PC_FLAG,
    DIM_POS_ENC, DIM_OPCODE, N_OPCODE_BITS,
    DIM_OPERAND, N_OPERAND_BITS,
    DIM_PC_PTR, DIM_FETCHED_OPCODE, DIM_FETCHED_OPERAND,
    DIM_SP_FLAG, DIM_SP_PTR, DIM_STACK_TOP_VAL,
)


def make_fetch_weights() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,  # head 0: K, Q, V (fetch PC info)
    torch.Tensor, torch.Tensor, torch.Tensor,  # head 1: K, Q, V (fetch SP info)
]:
    """Build attention weights for Layer 0.

    Head 0: Fetch instruction at PC.
      All columns attend to the PC-flagged column.
      V copies: pos_enc → PC_PTR, opcode → FETCHED_OPCODE, operand → FETCHED_OPERAND.

    Head 1: Fetch stack pointer info.
      All columns attend to the SP-flagged column.
      V copies: pos_enc → SP_PTR.
    """
    # ── Head 0: attend to PC-flagged column ──
    W_K0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    W_K0[0, DIM_PC_FLAG] = 50.0  # only PC column produces nonzero key

    W_Q0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    # Q[0] must be positive constant for all columns.
    # type_tag has exactly one 1-bit per column → sum = 1.
    for t in range(N_TYPE):
        W_Q0[0, DIM_TYPE + t] = 50.0  # Q[0] = 50 for every column

    W_V0 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    # Copy pos_enc of PC column → DIM_PC_PTR
    for i in range(N_POS_BITS):
        W_V0[DIM_PC_PTR + i, DIM_POS_ENC + i] = 1.0
    # Copy opcode → DIM_FETCHED_OPCODE
    for i in range(N_OPCODE_BITS):
        W_V0[DIM_FETCHED_OPCODE + i, DIM_OPCODE + i] = 1.0
    # Copy operand → DIM_FETCHED_OPERAND
    for i in range(N_OPERAND_BITS):
        W_V0[DIM_FETCHED_OPERAND + i, DIM_OPERAND + i] = 1.0

    # ── Head 1: attend to SP-flagged column ──
    W_K1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    W_K1[0, DIM_SP_FLAG] = 50.0

    W_Q1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for t in range(N_TYPE):
        W_Q1[0, DIM_TYPE + t] = 50.0

    W_V1 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    # Copy pos_enc of SP column → DIM_SP_PTR
    for i in range(N_POS_BITS):
        W_V1[DIM_SP_PTR + i, DIM_POS_ENC + i] = 1.0
    # Copy value at SP → DIM_STACK_TOP_VAL
    W_V1[DIM_STACK_TOP_VAL, DIM_VALUE] = 1.0

    return W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1
