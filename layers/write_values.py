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
    """Layer 6 MLP: Compute per-bit match counts.

    For each write target pointer, compute how many bits of pos_enc match.
    Uses 2*N_POS_BITS = 14 hidden units per target pointer.
    4 targets × 14 = 56 hidden units.

    But we also need instruction-flag gating so match counts are 0 when
    the instruction doesn't write. Use S-gating on the flag sum.

    Actually, we DON'T gate here — we compute raw match counts.
    The gating happens in layer 7 where we combine match_count + flag.
    This is simpler and the match_count being nonzero for non-write
    instructions is harmless if layer 7 gates on the flag.

    However, there's a problem: DIM_ZERO_TEST currently holds the zero_test
    result from layer 4. Since MLP is residual, layer 6 ADDS to it.
    We need it to contain ONLY the match count, not zero_test + match_count.

    Solution: The cleanup layer will zero everything. But the cleanup runs
    AFTER the writes. We need the match count to be clean for layer 7.

    Fix: Subtract the old value of these dims in the match computation.
    match_count = (per-bit sum) - old_dim_value.
    Since per-bit sum is computed in hidden units and the old value is in
    the input, we can include -old_value in the linear combination:

    W1 terms: per-bit matching (pos_enc/ptr bits) + (-1) * old_match_dim
    b1: 0 (no offset needed for per-bit matching)
    W2: output to match dim, also subtract old value via second hidden unit

    Actually easier: just have the W2 output subtract the old value.
    h_sub = ReLU(old_dim_val), h_sub_neg = ReLU(-old_dim_val)
    output = match_count_from_bits - (h_sub - h_sub_neg)
    = match_count_from_bits - old_dim_val

    So: output_dim_new = old_dim_val + match_count_from_bits - old_dim_val
                       = match_count_from_bits  ✓

    This needs 2 extra hidden units per match dim. Total: 56 + 8 = 64 units.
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
    """Layer 7 MLP: Use match counts to gate value writes.

    For each write type, uses S-gating where the gate reads the match_count dim:
      h_pos = ReLU(S * match_count + S * flag_sum + (RESULT - VALUE) - S * (N_POS_BITS + 1) + S * 0.5)
      h_neg = ReLU(S * match_count + S * flag_sum - (RESULT - VALUE) - S * (N_POS_BITS + 1) + S * 0.5)

    When match_count = N_POS_BITS AND flag = 1:
      S * 7 + S * 1 = 8S. Threshold = S * 7.5. So 8S - 7.5S = 0.5S.
      h_pos = ReLU(0.5S + (RESULT-VALUE)) = 0.5S + (RESULT-VALUE) for reasonable values
      h_neg = ReLU(0.5S - (RESULT-VALUE))
      h_pos - h_neg = 2*(RESULT-VALUE)... wait that's not right.

    Let me think more carefully. The match_count is 0..7 (integer).
    We need: output != 0 IFF match_count == 7 AND flag == 1.

    Use: S_scale * (match_count + flag_sum - N_POS_BITS - 1 + 0.5)
    = S_scale * (7 + 1 - 7 - 1 + 0.5) = 0.5 * S_scale when both match
    = S_scale * (6 + 1 - 7 - 1 + 0.5) = -0.5 * S_scale when match_count=6

    Then gate = ReLU(0.5 * S_scale + delta) vs ReLU(0.5 * S_scale - delta)
    where delta = RESULT - VALUE.

    For S_scale = 1000: gate_strength = 500. For |delta| < 500, both h_pos and
    h_neg are active: h_pos - h_neg = 2*delta. Scale by 0.5 in W2.

    When NOT matching: gate_strength = -500 or less. For |delta| < 500,
    both h values = 0. Perfect!

    So the formula is:
      S_scale = 1000
      threshold = S_scale * (N_POS_BITS + 1 - 0.5) = 7500
      h_pos = ReLU(S_scale * match_count + S_scale * flag_sum + delta - threshold)
      h_neg = ReLU(S_scale * match_count + S_scale * flag_sum - delta - threshold)
      output = 0.5 * (h_pos - h_neg)

    When match (match=7, flag=1): h_pos = 500 + delta, h_neg = 500 - delta
      0.5 * (500+d - (500-d)) = 0.5 * 2d = d ✓
    When near-miss (match=6, flag=1): inner = -500 + delta
      For |delta| < 500: h_pos = 0, h_neg = 0 → output = 0 ✓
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
