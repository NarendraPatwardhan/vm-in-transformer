"""Tests for VMState <-> tensor encoding round-trip."""

import torch
from vm.program import assemble
from vm.state import VMState
from transformer.encoding import encode_state, decode_state, binary_pos_encoding
from transformer.config import N_POS_BITS, SEQ_LEN


def test_pos_encoding_self_dot():
    """p_i . p_i should equal N_POS_BITS for all positions."""
    for i in range(SEQ_LEN):
        pe = binary_pos_encoding(i)
        dot = sum(a * b for a, b in zip(pe, pe))
        assert dot == N_POS_BITS


def test_pos_encoding_distinct():
    """p_i . p_j < N_POS_BITS for i != j."""
    for i in range(SEQ_LEN):
        pi = binary_pos_encoding(i)
        for j in range(SEQ_LEN):
            if i != j:
                dot = sum(a * b for a, b in zip(pi, binary_pos_encoding(j)))
                assert dot < N_POS_BITS


def test_roundtrip_initial():
    """Encode initial state, decode, verify match."""
    prog = assemble("PUSH 5\nADD\nHALT")
    state = VMState()
    X = encode_state(state, prog)
    recovered = decode_state(X, len(prog))
    assert recovered.pc == 0
    assert recovered.stack == []
    assert recovered.sp == -1
    from transformer.config import N_MEMORY
    assert recovered.memory == [0] * N_MEMORY


def test_roundtrip_with_stack():
    """Encode state with stack values, decode, verify."""
    prog = assemble("PUSH 5\nPUSH 10\nADD\nHALT")
    state = VMState(pc=2, stack=[5, 10], sp=1)
    X = encode_state(state, prog)
    recovered = decode_state(X, len(prog))
    assert recovered.pc == 2
    assert recovered.stack == [5, 10]
    assert recovered.sp == 1


def test_roundtrip_with_memory():
    """Encode state with memory values, decode, verify."""
    prog = assemble("PUSH 42\nSTORE 3\nHALT")
    from transformer.config import N_MEMORY
    mem = [0] * N_MEMORY
    mem[3] = 42
    state = VMState(pc=2, stack=[], sp=-1, memory=mem)
    X = encode_state(state, prog)
    recovered = decode_state(X, len(prog))
    assert recovered.memory[3] == 42


def test_tensor_shape():
    from transformer.config import D_MODEL, SEQ_LEN
    prog = assemble("PUSH 1\nHALT")
    state = VMState()
    X = encode_state(state, prog)
    assert X.shape == (D_MODEL, SEQ_LEN)
    assert X.dtype == torch.float64
