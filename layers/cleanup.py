"""Construct weights for Layer 8: Scratch Cleanup.

Zero out all computed/scratch dimensions to prepare for the next instruction cycle.
Since MLP is residual (X_new = X + W2 @ ReLU(W1 @ X + b1) + b2), we need to
output -X[d] for each scratch dimension d.

For any real value x:
  x = ReLU(x) - ReLU(-x)
So:
  -x = ReLU(-x) - ReLU(x)

For each scratch dim d, use 2 hidden units:
  h_pos = ReLU(X[d])
  h_neg = ReLU(-X[d])
  output[d] = -h_pos + h_neg = -(ReLU(x) - ReLU(-x)) = -x
  X_new[d] = X[d] + (-x) = 0  ✓
"""

import torch
from transformer.config import (
    D_MODEL, N_POS_BITS, N_OPCODE_BITS, N_OPERAND_BITS, N_INSTR_FLAGS,
    DIM_FETCHED_OPCODE, DIM_FETCHED_OPERAND, DIM_FETCHED_VALUE,
    DIM_INSTR_FLAGS,
    DIM_STACK_TOP_VAL, DIM_STACK_SEC_VAL,
    DIM_RESULT, DIM_RESULT2,
    DIM_JUMP_FLAG, DIM_ZERO_TEST, DIM_SP_DELTA,
    DIM_MEM_VAL,
    DIM_MUL_SUM, DIM_MUL_DIFF, DIM_GT_DIFF, DIM_RET_ADDR,
    DIM_PC_PTR, DIM_SP_PTR, DIM_SP_M1_PTR, DIM_OPERAND_PTR,
    DIM_NEW_SP_PTR, DIM_NEW_PC_PTR,
)


def make_cleanup_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build MLP weights for Layer 8: zero all scratch dimensions.

    Returns (W1, b1, W2, b2).
    """
    # Collect all scratch dimensions that need to be zeroed
    scratch_dims = []

    # Fetched instruction data
    scratch_dims.extend(range(DIM_FETCHED_OPCODE, DIM_FETCHED_OPCODE + N_OPCODE_BITS))
    scratch_dims.extend(range(DIM_FETCHED_OPERAND, DIM_FETCHED_OPERAND + N_OPERAND_BITS))
    scratch_dims.append(DIM_FETCHED_VALUE)

    # Instruction flags
    scratch_dims.extend(range(DIM_INSTR_FLAGS, DIM_INSTR_FLAGS + N_INSTR_FLAGS))

    # Read values
    scratch_dims.append(DIM_STACK_TOP_VAL)
    scratch_dims.append(DIM_STACK_SEC_VAL)

    # Computed results
    scratch_dims.append(DIM_RESULT)
    scratch_dims.append(DIM_RESULT2)
    scratch_dims.append(DIM_JUMP_FLAG)
    scratch_dims.append(DIM_ZERO_TEST)
    scratch_dims.append(DIM_SP_DELTA)
    scratch_dims.append(DIM_MEM_VAL)
    scratch_dims.append(DIM_MUL_SUM)
    scratch_dims.append(DIM_MUL_DIFF)
    scratch_dims.append(DIM_GT_DIFF)
    scratch_dims.append(DIM_RET_ADDR)

    # Pointers
    scratch_dims.extend(range(DIM_PC_PTR, DIM_PC_PTR + N_POS_BITS))
    scratch_dims.extend(range(DIM_SP_PTR, DIM_SP_PTR + N_POS_BITS))
    scratch_dims.extend(range(DIM_SP_M1_PTR, DIM_SP_M1_PTR + N_POS_BITS))
    scratch_dims.extend(range(DIM_OPERAND_PTR, DIM_OPERAND_PTR + N_POS_BITS))
    scratch_dims.extend(range(DIM_NEW_SP_PTR, DIM_NEW_SP_PTR + N_POS_BITS))
    scratch_dims.extend(range(DIM_NEW_PC_PTR, DIM_NEW_PC_PTR + N_POS_BITS))

    n_dims = len(scratch_dims)
    hidden = 2 * n_dims  # 2 hidden units per dim (pos + neg)

    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    for i, d in enumerate(scratch_dims):
        h_pos = 2 * i
        h_neg = 2 * i + 1

        # h_pos = ReLU(X[d])
        W1[h_pos, d] = 1.0
        # h_neg = ReLU(-X[d])
        W1[h_neg, d] = -1.0

        # output[d] = -h_pos + h_neg = -X[d]
        W2[d, h_pos] = -1.0
        W2[d, h_neg] = 1.0

    return W1, b1, W2, b2
