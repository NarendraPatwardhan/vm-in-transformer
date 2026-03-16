"""Instruction Set Architecture for the toy stack-based VM."""

from enum import IntEnum
from typing import NamedTuple


class Opcode(IntEnum):
    NOP = 0x00
    PUSH = 0x01
    POP = 0x02
    ADD = 0x03
    SUB = 0x04
    DUP = 0x05
    SWAP = 0x06
    LOAD = 0x07
    STORE = 0x08
    JZ = 0x09
    HALT = 0x0A


# Which opcodes take an operand
HAS_OPERAND = {Opcode.PUSH, Opcode.LOAD, Opcode.STORE, Opcode.JZ}

NUM_OPCODES = len(Opcode)  # 11


class Instruction(NamedTuple):
    opcode: Opcode
    operand: int = 0  # only meaningful for HAS_OPERAND opcodes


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
