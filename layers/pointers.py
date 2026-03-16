"""Construct weights for Layer 6: Compute NEW_SP_PTR and NEW_PC_PTR."""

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
    DIM_RET_ADDR,
    STACK_OFFSET, PROGRAM_OFFSET,
    N_STACK, N_PROGRAM,
)
from transformer.encoding import binary_pos_encoding


def make_compute_new_pointers_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute NEW_SP_PTR and NEW_PC_PTR via instruction-gated lookup tables."""
    n_pc = N_PROGRAM

    sp_columns = [STACK_OFFSET - 1] + [STACK_OFFSET + si for si in range(N_STACK)]
    n_sp = len(sp_columns)

    delta_plus_flags = [Opcode.CALL, Opcode.PUSH, Opcode.DUP, Opcode.LOAD]
    delta_minus_flags = [Opcode.JZ, Opcode.RET, Opcode.POP, Opcode.STORE,
                         Opcode.ADD, Opcode.SUB, Opcode.MUL, Opcode.DIV, Opcode.GT]
    delta_zero_flags = [Opcode.NOP, Opcode.HALT, Opcode.SWAP]

    # Instructions where PC = PC+1 (normal advance)
    pc_plus1_flags = [op for op in Opcode
                      if op not in (Opcode.JZ, Opcode.CALL, Opcode.RET)]

    # Hidden: SP groups + PC+1 + JZ jump + JZ no-jump + CALL jump + RET jump
    hidden = n_sp * 3 + n_pc + n_pc + n_pc + n_pc + n_pc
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
        b1[h] = -(2 * N_POS_BITS - 1)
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
        new_col = max(sp_col - 1, STACK_OFFSET - 1)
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

    # ── PC+1 group (for instructions that just advance PC) ──
    base_pc = 3 * n_sp
    for pi in range(n_pc):
        h = base_pc + pi
        pc_col = PROGRAM_OFFSET + pi
        pc_pe = binary_pos_encoding(pc_col)
        for b in range(N_POS_BITS):
            W1[h, DIM_PC_PTR + b] = pc_pe[b]
        for op in pc_plus1_flags:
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
        W1[h, DIM_INSTR_FLAGS + Opcode.JZ.value] = float(N_POS_BITS + N_OPERAND_BITS)
        W1[h, DIM_ZERO_TEST] = float(N_POS_BITS + N_OPERAND_BITS)
        for b_idx in range(N_OPERAND_BITS):
            W1[h, DIM_FETCHED_OPERAND + b_idx] = float(op_enc[b_idx])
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

    # ── CALL: PC = PROGRAM_OFFSET + operand (same pattern as JZ jump but no zero_test) ──
    base_call = base_jz_nojump + n_pc
    for addr in range(n_pc):
        h = base_call + addr
        op_enc = encode_operand(addr)
        W1[h, DIM_INSTR_FLAGS + Opcode.CALL.value] = float(N_POS_BITS + N_OPERAND_BITS)
        for b_idx in range(N_OPERAND_BITS):
            W1[h, DIM_FETCHED_OPERAND + b_idx] = float(op_enc[b_idx])
        # Threshold: flag(N+8) + operand(8) = N+16, need both
        b1[h] = -(N_POS_BITS + 2 * N_OPERAND_BITS - 1)
        target_col = PROGRAM_OFFSET + addr
        target_pe = binary_pos_encoding(target_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_PC_PTR + b, h] = target_pe[b]

    # ── RET: PC = PROGRAM_OFFSET + return_address (from DIM_RET_ADDR) ──
    # Uses gated triangular bump: is_zero(ret_addr - addr) when flag_RET=1.
    # is_zero(x) = ReLU(S*f + x + 1 - S) - 2*ReLU(S*f + x - S) + ReLU(S*f + x - 1 - S)
    # = 1 when flag=1 and x=0, 0 otherwise.
    base_ret = base_call + n_pc
    hidden_needed = base_ret + 3 * n_pc
    if hidden_needed > hidden:
        W1_new = torch.zeros(hidden_needed, D_MODEL, dtype=torch.float64)
        b1_new = torch.zeros(hidden_needed, dtype=torch.float64)
        W2_new = torch.zeros(D_MODEL, hidden_needed, dtype=torch.float64)
        b2_new = torch.zeros(D_MODEL, dtype=torch.float64)
        W1_new[:hidden] = W1
        b1_new[:hidden] = b1
        W2_new[:, :hidden] = W2
        W1, b1, W2, b2 = W1_new, b1_new, W2_new, b2_new
        hidden = hidden_needed

    S_ret = 1000.0
    for addr in range(n_pc):
        ha = base_ret + 3 * addr
        hb = base_ret + 3 * addr + 1
        hc = base_ret + 3 * addr + 2

        # x = ret_addr - addr
        # h_a = ReLU(S*flag + x + 1 - S) = ReLU(S*flag + ret_addr - addr + 1 - S)
        W1[ha, DIM_INSTR_FLAGS + Opcode.RET.value] = S_ret
        W1[ha, DIM_RET_ADDR] = 1.0
        b1[ha] = -addr + 1.0 - S_ret

        # h_b = ReLU(S*flag + x - S) = ReLU(S*flag + ret_addr - addr - S)
        W1[hb, DIM_INSTR_FLAGS + Opcode.RET.value] = S_ret
        W1[hb, DIM_RET_ADDR] = 1.0
        b1[hb] = -addr - S_ret

        # h_c = ReLU(S*flag + x - 1 - S)
        W1[hc, DIM_INSTR_FLAGS + Opcode.RET.value] = S_ret
        W1[hc, DIM_RET_ADDR] = 1.0
        b1[hc] = -addr - 1.0 - S_ret

        # is_zero = h_a - 2*h_b + h_c → output pos_enc of target
        target_col = PROGRAM_OFFSET + addr
        target_pe = binary_pos_encoding(target_col)
        for b in range(N_POS_BITS):
            W2[DIM_NEW_PC_PTR + b, ha] = target_pe[b]
            W2[DIM_NEW_PC_PTR + b, hb] = -2.0 * target_pe[b]
            W2[DIM_NEW_PC_PTR + b, hc] = target_pe[b]

    return W1, b1, W2, b2
