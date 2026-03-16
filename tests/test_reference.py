"""Tests for the reference interpreter."""

from vm.program import assemble
from vm.reference_interpreter import step, run
from vm.state import VMState


def test_push_halt():
    prog = assemble("PUSH 42\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [42]
    assert final.halted


def test_add():
    prog = assemble("PUSH 3\nPUSH 4\nADD\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [7]


def test_sub():
    prog = assemble("PUSH 10\nPUSH 3\nSUB\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [7]


def test_dup():
    prog = assemble("PUSH 5\nDUP\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [5, 5]


def test_swap():
    prog = assemble("PUSH 1\nPUSH 2\nSWAP\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [2, 1]


def test_pop():
    prog = assemble("PUSH 1\nPUSH 2\nPOP\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [1]


def test_load_store():
    prog = assemble("PUSH 42\nSTORE 3\nLOAD 3\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [42]
    assert final.memory[3] == 42


def test_jz_taken():
    prog = assemble("PUSH 0\nJZ 3\nHALT\nPUSH 99\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [99]
    assert final.halted


def test_jz_not_taken():
    prog = assemble("PUSH 1\nJZ 3\nHALT\nPUSH 99\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == []
    assert final.halted


def test_countdown():
    """Count from 3 to 0 using a loop."""
    prog = assemble(
        "PUSH 3\n"    # 0: initial value
        "DUP\n"       # 1: dup for test
        "JZ 7\n"      # 2: if 0, jump to halt
        "PUSH 1\n"    # 3: push 1
        "SUB\n"       # 4: counter - 1
        "PUSH 0\n"    # 5: push 0
        "JZ 1\n"      # 6: unconditional jump back (0==0 always true)
        "HALT\n"      # 7: done
    )
    trace = run(prog)
    final = trace[-1]
    assert final.halted
    assert final.stack == [0]


def test_nop():
    prog = assemble("NOP\nPUSH 1\nHALT")
    trace = run(prog)
    final = trace[-1]
    assert final.stack == [1]


def test_trace_length():
    prog = assemble("PUSH 1\nPUSH 2\nADD\nHALT")
    trace = run(prog)
    # initial state + 3 instructions + halt = 5 states
    assert len(trace) == 5
