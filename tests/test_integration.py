"""End-to-end integration tests: transformer output == reference interpreter."""

import pytest
from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM


@pytest.fixture(scope="module")
def vm():
    return TransformerVM()


def test_push_halt(vm):
    prog = assemble("PUSH 42\nHALT")
    tf_trace = vm.run(prog)
    ref_trace = ref_run(prog)

    assert len(tf_trace) == len(ref_trace)
    for i, (tf, ref) in enumerate(zip(tf_trace, ref_trace)):
        assert tf.stack == ref.stack, f"Step {i}: stack {tf.stack} != {ref.stack}"
        assert tf.pc == ref.pc, f"Step {i}: pc {tf.pc} != {ref.pc}"


def test_add(vm):
    prog = assemble("PUSH 3\nPUSH 4\nADD\nHALT")
    tf_trace = vm.run(prog)
    ref_trace = ref_run(prog)

    assert len(tf_trace) == len(ref_trace)
    final_tf = tf_trace[-1]
    final_ref = ref_trace[-1]
    assert final_tf.stack == final_ref.stack
    assert final_tf.halted == final_ref.halted


def test_sub(vm):
    prog = assemble("PUSH 10\nPUSH 3\nSUB\nHALT")
    tf_trace = vm.run(prog)
    ref_trace = ref_run(prog)

    final_tf = tf_trace[-1]
    final_ref = ref_trace[-1]
    assert final_tf.stack == final_ref.stack


def test_dup(vm):
    prog = assemble("PUSH 5\nDUP\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [5, 5]


def test_pop(vm):
    prog = assemble("PUSH 1\nPUSH 2\nPOP\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [1]


def test_swap(vm):
    prog = assemble("PUSH 1\nPUSH 2\nSWAP\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [2, 1]


def test_load_store(vm):
    prog = assemble("PUSH 42\nSTORE 3\nLOAD 3\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [42]
    assert final.memory[3] == 42


def test_jz_taken(vm):
    prog = assemble("PUSH 0\nJZ 3\nHALT\nPUSH 99\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [99]


def test_jz_not_taken(vm):
    prog = assemble("PUSH 1\nJZ 3\nHALT\nPUSH 99\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == []
    assert final.halted


def test_nop(vm):
    prog = assemble("NOP\nPUSH 1\nHALT")
    tf_trace = vm.run(prog)
    final = tf_trace[-1]
    assert final.stack == [1]


def test_countdown(vm):
    """Count from 3 to 0 using a loop."""
    prog = assemble(
        "PUSH 3\n"    # 0
        "DUP\n"       # 1
        "JZ 7\n"      # 2: if 0, jump to halt
        "PUSH 1\n"    # 3
        "SUB\n"       # 4: counter - 1
        "PUSH 0\n"    # 5
        "JZ 1\n"      # 6: unconditional jump back (0==0)
        "HALT\n"      # 7
    )
    tf_trace = vm.run(prog)
    ref_trace = ref_run(prog)

    final_tf = tf_trace[-1]
    final_ref = ref_trace[-1]
    assert final_tf.stack == final_ref.stack
    assert final_tf.halted


def test_full_trace_match(vm):
    """Verify full execution trace matches step-by-step."""
    prog = assemble("PUSH 3\nPUSH 4\nADD\nHALT")
    tf_trace = vm.run(prog)
    ref_trace = ref_run(prog)

    assert len(tf_trace) == len(ref_trace), \
        f"Trace lengths differ: {len(tf_trace)} vs {len(ref_trace)}"

    for i, (tf, ref) in enumerate(zip(tf_trace, ref_trace)):
        assert tf.pc == ref.pc, f"Step {i}: pc {tf.pc} != {ref.pc}"
        assert tf.stack == ref.stack, f"Step {i}: stack {tf.stack} != {ref.stack}"
        assert tf.memory == ref.memory, f"Step {i}: memory differs"
