"""Construct weights for Layers 6-7: Value Writes.

Two-layer approach to handle the position-match gap problem:

Layer 6 (MLP): Compute per-bit match counts between pos_enc and target pointers.
  For each pair of +1/-1 bits (pos_enc[b], ptr[b]):
    agree_b = ReLU(pos_enc[b] + ptr[b] - 1)    → 1 if both +1, else 0
    disagree_b = ReLU(-pos_enc[b] - ptr[b] - 1) → 1 if both -1, else 0
    bit_match_b = agree_b + disagree_b           → 1 if same, 0 if different
  match_count = Σ bit_match_b = N_POS_BITS if full match

  Output match_counts into dedicated scratch dims (we reuse existing ones that
  have been read and are no longer needed).

Layer 7 (MLP): Threshold match counts + S-gate the value write.
  For each target column c:
    gate = match_count - (N_POS_BITS - 0.5) → 0.5 if match, ≤ -0.5 if not
    gated_delta = S_gating(gate, RESULT - VALUE)
    → adds RESULT - VALUE to DIM_VALUE of target column, 0 for others

  The S-gating trick reads the match_count (stored in a dim) and uses S=1000
  to ensure the value only passes through when gate > 0.
"""

import torch
from vm.isa import Opcode
from transformer.config import (
    D_MODEL, N_POS_BITS,
    DIM_VALUE, DIM_POS_ENC,
    DIM_INSTR_FLAGS,
    DIM_RESULT, DIM_RESULT2,
    DIM_STACK_TOP_VAL,
    DIM_NEW_SP_PTR, DIM_SP_PTR, DIM_SP_M1_PTR, DIM_OPERAND_PTR,
    DIM_ZERO_TEST, DIM_JUMP_FLAG, DIM_MEM_VAL, DIM_SP_DELTA,
    STACK_OFFSET, MEMORY_OFFSET,
    N_STACK, N_MEMORY,
)
from transformer.encoding import binary_pos_encoding

# Reuse scratch dims for match counts (these have been read and are no longer needed):
# DIM_ZERO_TEST → match_count_stack (NEW_SP_PTR match)
# DIM_JUMP_FLAG → match_count_swap_sp (SP_PTR match for SWAP)
# DIM_MEM_VAL → match_count_swap_sp1 (SP_M1_PTR match for SWAP)
# DIM_SP_DELTA → match_count_mem (OPERAND_PTR match for STORE)
DIM_MATCH_STACK = DIM_ZERO_TEST
DIM_MATCH_SWAP_SP = DIM_JUMP_FLAG
DIM_MATCH_SWAP_SP1 = DIM_MEM_VAL
DIM_MATCH_MEM = DIM_SP_DELTA


def make_match_count_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 7 MLP: Compute per-bit match counts between pos_enc and target pointers.

    For each of 4 write targets, uses 2*N_POS_BITS hidden units for per-bit
    matching plus 2 units to subtract the old dimension value (since MLP is
    residual, we need to cancel any prior content in the match-count dims).

    Total: 4 * (2*N_POS_BITS + 2) hidden units.
    """
    n_bits = N_POS_BITS  # 7
    n_targets = 4
    hidden = n_targets * (2 * n_bits + 2)  # 4 * 16 = 64

    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    targets = [
        (DIM_NEW_SP_PTR, DIM_MATCH_STACK),    # stack write target
        (DIM_SP_PTR, DIM_MATCH_SWAP_SP),       # SWAP at SP
        (DIM_SP_M1_PTR, DIM_MATCH_SWAP_SP1),   # SWAP at SP-1
        (DIM_OPERAND_PTR, DIM_MATCH_MEM),      # STORE to memory
    ]

    h = 0
    for ptr_start, match_dim in targets:
        ptr_dims = list(range(ptr_start, ptr_start + n_bits))

        # Per-bit matching: 2 units per bit
        for b in range(n_bits):
            # h_agree = ReLU(pos_enc[b] + ptr[b] - 1) → 1 if both +1
            W1[h, DIM_POS_ENC + b] = 1.0
            W1[h, ptr_dims[b]] = 1.0
            b1[h] = -1.0
            W2[match_dim, h] = 1.0
            h += 1

            # h_disagree = ReLU(-pos_enc[b] - ptr[b] - 1) → 1 if both -1
            W1[h, DIM_POS_ENC + b] = -1.0
            W1[h, ptr_dims[b]] = -1.0
            b1[h] = -1.0
            W2[match_dim, h] = 1.0
            h += 1

        # Subtract old value of match_dim (to make output = match_count only)
        # h_old_pos = ReLU(old_match_dim)
        W1[h, match_dim] = 1.0
        W2[match_dim, h] = -1.0
        h += 1
        # h_old_neg = ReLU(-old_match_dim)
        W1[h, match_dim] = -1.0
        W2[match_dim, h] = 1.0
        h += 1

    assert h == hidden
    return W1, b1, W2, b2


def make_gated_write_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 8 MLP: Use match counts to gate value writes.

    For each write type, the gate combines match_count and instruction flags:
      threshold = S * (N_POS_BITS + 1 - 0.5)
      h_pos = ReLU(S * match_count + S * flag_sum + (RESULT - VALUE) - threshold)
      h_neg = ReLU(S * match_count + S * flag_sum - (RESULT - VALUE) - threshold)
      output = 0.5 * (h_pos - h_neg) = delta when match, 0 otherwise

    Gate opens (inner = +500) only when match_count = N_POS_BITS AND flag = 1.
    Gate stays shut (inner = -500) for any mismatch, keeping |delta| < 500 safe.
    """
    S = 1000.0
    threshold = S * (N_POS_BITS + 1 - 0.5)  # 7500

    # Write groups:
    # A: Stack write (PUSH/ADD/SUB/DUP/LOAD): match=DIM_MATCH_STACK, val=DIM_RESULT
    # B: SWAP at SP: match=DIM_MATCH_SWAP_SP, val=DIM_RESULT
    # C: SWAP at SP-1: match=DIM_MATCH_SWAP_SP1, val=DIM_RESULT2
    # D: STORE to mem: match=DIM_MATCH_MEM, val=DIM_STACK_TOP_VAL
    # Each: 2 hidden units. Total: 8 hidden units.

    hidden = 8
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    write_groups = [
        (DIM_MATCH_STACK, DIM_RESULT, [Opcode.CALL, Opcode.PUSH, Opcode.DUP, Opcode.LOAD,
                                       Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.DIV, Opcode.GT]),
        (DIM_MATCH_SWAP_SP, DIM_RESULT, [Opcode.SWAP]),
        (DIM_MATCH_SWAP_SP1, DIM_RESULT2, [Opcode.SWAP]),
        (DIM_MATCH_MEM, DIM_STACK_TOP_VAL, [Opcode.STORE]),
    ]

    h = 0
    for match_dim, val_dim, flag_ops in write_groups:
        # h_pos = ReLU(S*match_count + S*flag_sum + (val - VALUE) - threshold)
        W1[h, match_dim] = S
        for op in flag_ops:
            W1[h, DIM_INSTR_FLAGS + op.value] = S
        W1[h, val_dim] = 1.0       # + value to write
        W1[h, DIM_VALUE] = -1.0    # - old value (delta)
        b1[h] = -threshold

        # h_neg = ReLU(S*match_count + S*flag_sum - (val - VALUE) - threshold)
        W1[h+1, match_dim] = S
        for op in flag_ops:
            W1[h+1, DIM_INSTR_FLAGS + op.value] = S
        W1[h+1, val_dim] = -1.0
        W1[h+1, DIM_VALUE] = 1.0
        b1[h+1] = -threshold

        # output = 0.5 * (h_pos - h_neg) = delta when match, 0 otherwise
        W2[DIM_VALUE, h] = 0.5
        W2[DIM_VALUE, h+1] = -0.5

        h += 2

    assert h == hidden
    return W1, b1, W2, b2
