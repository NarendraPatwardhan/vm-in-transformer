"""Construct weights for Layer 5: Compute NEW_SP_PTR and NEW_PC_PTR."""

import torch
from vm.isa import Opcode, encode_operand
from transformer.config import (
    D_MODEL, HEAD_DIM, N_POS_BITS, N_OPERAND_BITS,
    DIM_POS_ENC,
    DIM_SP_PTR, DIM_PC_PTR,
    DIM_NEW_SP_PTR, DIM_NEW_PC_PTR,
    DIM_INSTR_FLAGS,
    DIM_ZERO_TEST,
    DIM_FETCHED_OPERAND,
    STACK_OFFSET, PROGRAM_OFFSET,
    N_STACK, N_PROGRAM,
)
from transformer.encoding import binary_pos_encoding


def make_compute_new_pointers_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 5 MLP: Compute NEW_SP_PTR and NEW_PC_PTR.

    SP positions include the sentinel at STACK_OFFSET-1 (empty stack).
    """
    n_pc = N_PROGRAM  # 32

    # SP columns: sentinel (STACK_OFFSET-1) + stack columns (STACK_OFFSET..STACK_OFFSET+15)
    sp_columns = [STACK_OFFSET - 1] + [STACK_OFFSET + si for si in range(N_STACK)]
    n_sp = len(sp_columns)  # 17

    delta_plus_flags = [Opcode.PUSH, Opcode.DUP, Opcode.LOAD]
    delta_minus_flags = [Opcode.POP, Opcode.ADD, Opcode.SUB, Opcode.STORE, Opcode.JZ]
    delta_zero_flags = [Opcode.NOP, Opcode.SWAP, Opcode.HALT]

    # Hidden units: n_sp*3 (SP groups) + n_pc (PC+1) + n_pc (JZ jump) + n_pc (JZ no-jump)
    hidden = n_sp * 3 + n_pc * 3
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    # ── SP+1 group ──
    for idx, sp_col in enumerate(sp_columns):
        h = idx
        sp_pe = binary_pos_encoding(sp_col)

        for b in range(N_POS_BITS):
            W1[h, DIM_SP_PTR + b] = sp_pe[b]
        for op in delta_plus_flags:
            W1[h, DIM_INSTR_FLAGS + op.value] = float(N_POS_BITS)
        b1[h] = -(2 * N_POS_BITS - 1)  # -13

        new_col = min(sp_col + 1, STACK_OFFSET + N_STACK - 1)
        new_pe = binary_pos_encoding(new_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_SP_PTR + b, h] = new_pe[b]

    # ── SP-1 group ──
    for idx, sp_col in enumerate(sp_columns):
        h = n_sp + idx
        sp_pe = binary_pos_encoding(sp_col)

        for b in range(N_POS_BITS):
            W1[h, DIM_SP_PTR + b] = sp_pe[b]
        for op in delta_minus_flags:
            W1[h, DIM_INSTR_FLAGS + op.value] = float(N_POS_BITS)
        b1[h] = -(2 * N_POS_BITS - 1)

        new_col = max(sp_col - 1, STACK_OFFSET - 1)  # clamp to sentinel
        new_pe = binary_pos_encoding(new_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_SP_PTR + b, h] = new_pe[b]

    # ── SP= group ──
    for idx, sp_col in enumerate(sp_columns):
        h = 2 * n_sp + idx
        sp_pe = binary_pos_encoding(sp_col)

        for b in range(N_POS_BITS):
            W1[h, DIM_SP_PTR + b] = sp_pe[b]
        for op in delta_zero_flags:
            W1[h, DIM_INSTR_FLAGS + op.value] = float(N_POS_BITS)
        b1[h] = -(2 * N_POS_BITS - 1)

        new_pe = binary_pos_encoding(sp_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_SP_PTR + b, h] = new_pe[b]

    # ── PC+1 group (for all non-JZ instructions) ──
    base_pc = 3 * n_sp
    non_jz_flags = [op for op in Opcode if op != Opcode.JZ]

    for pi in range(n_pc):
        h = base_pc + pi
        pc_col = PROGRAM_OFFSET + pi
        pc_pe = binary_pos_encoding(pc_col)

        for b in range(N_POS_BITS):
            W1[h, DIM_PC_PTR + b] = pc_pe[b]
        for op in non_jz_flags:
            W1[h, DIM_INSTR_FLAGS + op.value] = float(N_POS_BITS)
        b1[h] = -(2 * N_POS_BITS - 1)

        new_col = PROGRAM_OFFSET + min(pi + 1, N_PROGRAM - 1)
        new_pe = binary_pos_encoding(new_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_PC_PTR + b, h] = new_pe[b]

    # ── JZ + jump (zero_test=1): PC = PROGRAM_OFFSET + operand ──
    base_jz_jump = base_pc + n_pc

    for addr in range(n_pc):
        h = base_jz_jump + addr
        op_enc = encode_operand(addr)

        # Need: flag_JZ=1 AND zero_test=1 AND operand matches
        W1[h, DIM_INSTR_FLAGS + Opcode.JZ.value] = float(N_POS_BITS + N_OPERAND_BITS)
        W1[h, DIM_ZERO_TEST] = float(N_POS_BITS + N_OPERAND_BITS)
        for b_idx in range(N_OPERAND_BITS):
            W1[h, DIM_FETCHED_OPERAND + b_idx] = float(op_enc[b_idx])
        # Threshold: JZ(15) + zero(15) + operand(8) = 38, need all three
        b1[h] = -(2 * (N_POS_BITS + N_OPERAND_BITS) + N_OPERAND_BITS - 1)

        target_col = PROGRAM_OFFSET + addr
        target_pe = binary_pos_encoding(target_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_PC_PTR + b, h] = target_pe[b]

    # ── JZ + no-jump (zero_test=0): PC = PC + 1 ──
    base_jz_nojump = base_jz_jump + n_pc

    for pi in range(n_pc):
        h = base_jz_nojump + pi
        pc_col = PROGRAM_OFFSET + pi
        pc_pe = binary_pos_encoding(pc_col)

        scale_jz = 20.0
        W1[h, DIM_INSTR_FLAGS + Opcode.JZ.value] = scale_jz
        for b in range(N_POS_BITS):
            W1[h, DIM_PC_PTR + b] = pc_pe[b]
        W1[h, DIM_ZERO_TEST] = -scale_jz
        b1[h] = -(scale_jz + N_POS_BITS - 1)

        new_col = PROGRAM_OFFSET + min(pi + 1, N_PROGRAM - 1)
        new_pe = binary_pos_encoding(new_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_PC_PTR + b, h] = new_pe[b]

    return W1, b1, W2, b2
