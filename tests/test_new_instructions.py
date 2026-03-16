"""Tests for new instructions: GT, MUL, DIV, CALL, RET."""

import pytest
from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM


@pytest.fixture(scope="module")
def vm():
    return TransformerVM()


def test_gt_true(vm):
    prog = assemble("PUSH 5\nPUSH 3\nGT\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [1]


def test_gt_false(vm):
    prog = assemble("PUSH 3\nPUSH 5\nGT\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [0]


def test_gt_equal(vm):
    prog = assemble("PUSH 5\nPUSH 5\nGT\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [0]


def test_mul_basic(vm):
    prog = assemble("PUSH 6\nPUSH 7\nMUL\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [42]


def test_mul_zero(vm):
    prog = assemble("PUSH 100\nPUSH 0\nMUL\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [0]


def test_mul_large(vm):
    prog = assemble("PUSH 15\nPUSH 17\nMUL\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [255]


def test_div_basic(vm):
    prog = assemble("PUSH 42\nPUSH 6\nDIV\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [7]


def test_div_truncate(vm):
    prog = assemble("PUSH 10\nPUSH 3\nDIV\nHALT")
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [3]


def test_call_ret(vm):
    """Test CALL/RET. CALL pushes return addr on stack, RET pops and jumps."""
    prog = assemble(
        "CALL 3\n"      # 0: call subroutine at addr 3
        "HALT\n"        # 1: return here after subroutine
        "NOP\n"         # 2: padding
        # subroutine at addr 3: pushes 42 and returns
        "PUSH 42\n"     # 3: push a value
        "SWAP\n"        # 4: swap value and return address (ret addr was on top)
        "RET\n"         # 5: return (pops return addr = 1, jumps there)
    )
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [42]
    assert tf.halted


def test_call_with_arg(vm):
    """Test calling a subroutine with an argument."""
    prog = assemble(
        "PUSH 10\n"     # 0: push arg
        "CALL 4\n"      # 1: call inc(x) at addr 4 — pushes ret addr 2
        "HALT\n"        # 2: done
        "NOP\n"         # 3: padding
        # inc(x) at addr 4: stack is [x, ret_addr]
        "STORE 0\n"     # 4: save ret addr to mem[0]
        "PUSH 1\n"      # 5: push 1
        "ADD\n"         # 6: x + 1
        "LOAD 0\n"      # 7: load ret addr
        "RET\n"         # 8: return — stack has [x+1]
    )
    tf = vm.run(prog)[-1]
    ref = ref_run(prog)[-1]
    assert tf.stack == ref.stack == [11]
