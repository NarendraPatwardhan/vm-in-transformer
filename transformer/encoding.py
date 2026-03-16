"""Encode/decode VMState to/from (d_model, seq_len) tensor."""

import torch
import numpy as np

from vm.isa import Opcode, Instruction, encode_opcode, decode_opcode, encode_operand, decode_operand, HAS_OPERAND
from vm.state import VMState
from vm.program import Program
from transformer.config import (
    D_MODEL, SEQ_LEN, N_SCRATCH, N_STACK, N_MEMORY, N_PROGRAM,
    SCRATCH_OFFSET, STACK_OFFSET, MEMORY_OFFSET, PROGRAM_OFFSET,
    DIM_VALUE, DIM_TYPE, N_TYPE, DIM_OPCODE, N_OPCODE_BITS,
    DIM_OPERAND, N_OPERAND_BITS, DIM_SP_FLAG, DIM_PC_FLAG,
    DIM_POS_ENC, N_POS_BITS,
)


def binary_pos_encoding(pos: int, n_bits: int = N_POS_BITS) -> list[float]:
    """Binary positional encoding: +1 if bit set, -1 otherwise."""
    return [1.0 if (pos >> i) & 1 else -1.0 for i in range(n_bits)]


def encode_state(state: VMState, program: Program) -> torch.Tensor:
    """Encode full VM state + program into (D_MODEL, SEQ_LEN) float64 tensor."""
    X = torch.zeros(D_MODEL, SEQ_LEN, dtype=torch.float64)

    for col in range(SEQ_LEN):
        # Positional encoding
        pe = binary_pos_encoding(col)
        X[DIM_POS_ENC:DIM_POS_ENC + N_POS_BITS, col] = torch.tensor(pe, dtype=torch.float64)

    # Scratch columns (type tag = [1, 0, 0, 0])
    for i in range(N_SCRATCH):
        col = SCRATCH_OFFSET + i
        X[DIM_TYPE, col] = 1.0

    # Stack columns (type tag = [0, 1, 0, 0])
    for i in range(N_STACK):
        col = STACK_OFFSET + i
        X[DIM_TYPE + 1, col] = 1.0
        # Value
        if i <= state.sp:
            X[DIM_VALUE, col] = float(state.stack[i])
        # SP flag
        if i == state.sp:
            X[DIM_SP_FLAG, col] = 1.0

    # When stack is empty (SP=-1), set SP_FLAG on the column just before
    # the stack section (last scratch column). This way SP+1 via the lookup
    # table correctly gives STACK_OFFSET + 0.
    if state.sp < 0:
        X[DIM_SP_FLAG, STACK_OFFSET - 1] = 1.0

    # Memory columns (type tag = [0, 0, 1, 0])
    for i in range(N_MEMORY):
        col = MEMORY_OFFSET + i
        X[DIM_TYPE + 2, col] = 1.0
        X[DIM_VALUE, col] = float(state.memory[i])

    # Program columns (type tag = [0, 0, 0, 1])
    for i in range(N_PROGRAM):
        col = PROGRAM_OFFSET + i
        X[DIM_TYPE + 3, col] = 1.0
        if i < len(program):
            instr = program[i]
            # Opcode bits
            op_bits = encode_opcode(instr.opcode)
            X[DIM_OPCODE:DIM_OPCODE + N_OPCODE_BITS, col] = torch.tensor(
                op_bits, dtype=torch.float64
            )
            # Operand bits
            opr_bits = encode_operand(instr.operand)
            X[DIM_OPERAND:DIM_OPERAND + N_OPERAND_BITS, col] = torch.tensor(
                opr_bits, dtype=torch.float64
            )
        # PC flag
        if i == state.pc:
            X[DIM_PC_FLAG, col] = 1.0

    return X


def decode_state(X: torch.Tensor, program_len: int) -> VMState:
    """Decode (D_MODEL, SEQ_LEN) tensor back to VMState."""
    # Find SP (stack pointer)
    sp = -1
    for i in range(N_STACK):
        col = STACK_OFFSET + i
        if X[DIM_SP_FLAG, col].item() > 0.5:
            sp = i

    # Read stack values
    stack = []
    for i in range(sp + 1):
        col = STACK_OFFSET + i
        stack.append(round(X[DIM_VALUE, col].item()))

    # Read memory
    memory = []
    for i in range(N_MEMORY):
        col = MEMORY_OFFSET + i
        memory.append(round(X[DIM_VALUE, col].item()))

    # Find PC
    pc = 0
    for i in range(N_PROGRAM):
        col = PROGRAM_OFFSET + i
        if X[DIM_PC_FLAG, col].item() > 0.5:
            pc = i
            break

    # Check if halted (PC at HALT or past program)
    halted = False
    if pc >= program_len:
        halted = True

    return VMState(pc=pc, stack=stack, memory=memory, halted=halted, sp=sp)
