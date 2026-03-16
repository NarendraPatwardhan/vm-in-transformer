"""Instruction Set Architecture for the stack-based VM.

Opcodes grouped by category, WASM-inspired:
  0x00-0x04  Control flow
  0x05-0x08  Stack manipulation
  0x09-0x0A  Memory access
  0x0B-0x0F  Arithmetic & comparison
"""

from enum import IntEnum
from typing import NamedTuple


class Opcode(IntEnum):
    # Control flow
    NOP  = 0x00
    HALT = 0x01
    JZ   = 0x02    # pop; jump to operand if zero
    CALL = 0x03    # push return address (PC+1), jump to operand
    RET  = 0x04    # pop return address, jump there

    # Stack manipulation
    PUSH = 0x05    # push immediate operand
    POP  = 0x06
    DUP  = 0x07
    SWAP = 0x08

    # Memory access
    LOAD  = 0x09   # push mem[operand]
    STORE = 0x0A   # pop to mem[operand]

    # Arithmetic & comparison
    ADD = 0x0B     # pop b, a; push a + b
    SUB = 0x0C     # pop b, a; push a - b
    MUL = 0x0D     # pop b, a; push a * b
    DIV = 0x0E     # pop b, a; push a // b
    GT  = 0x0F     # pop b, a; push 1 if a > b else 0


HAS_OPERAND = {Opcode.JZ, Opcode.CALL, Opcode.PUSH, Opcode.LOAD, Opcode.STORE}

NUM_OPCODES = len(Opcode)  # 16


class Instruction(NamedTuple):
    opcode: Opcode
    operand: int = 0


def encode_opcode(op: Opcode, n_bits: int = 4) -> list[int]:
    """Encode opcode as binary list (LSB first), +1/-1 valued."""
    val = int(op)
    return [1 if (val >> i) & 1 else -1 for i in range(n_bits)]


def decode_opcode(bits: list[float], n_bits: int = 4) -> Opcode:
    """Decode +1/-1 binary list back to Opcode."""
    val = 0
    for i in range(n_bits):
        if bits[i] > 0:
            val |= 1 << i
    return Opcode(val)


def encode_operand(val: int, n_bits: int = 8) -> list[int]:
    """Encode integer operand as binary list (LSB first), +1/-1 valued."""
    return [1 if (val >> i) & 1 else -1 for i in range(n_bits)]


def decode_operand(bits: list[float], n_bits: int = 8) -> int:
    """Decode +1/-1 binary list back to integer."""
    val = 0
    for i in range(n_bits):
        if bits[i] > 0:
            val |= 1 << i
    return val
