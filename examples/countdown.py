"""Countdown from N to 0 using the TransformerVM."""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

prog = assemble(
    "PUSH 5\n"    # 0: initial counter
    "DUP\n"       # 1: dup for zero test
    "JZ 7\n"      # 2: if 0, jump to halt
    "PUSH 1\n"    # 3: push 1
    "SUB\n"       # 4: counter - 1
    "PUSH 0\n"    # 5: push 0
    "JZ 1\n"      # 6: unconditional jump back (0==0)
    "HALT\n"      # 7: done
)

print("=== Reference Interpreter ===")
ref_trace = ref_run(prog)
for i, state in enumerate(ref_trace):
    print(f"  Step {i}: PC={state.pc}, stack={state.stack[:state.sp+1]}")

print("\n=== Transformer VM ===")
vm = TransformerVM()
tf_trace = vm.run(prog)
for i, state in enumerate(tf_trace):
    print(f"  Step {i}: PC={state.pc}, stack={state.stack[:state.sp+1]}")

print(f"\nTraces match: {all(t.stack == r.stack and t.pc == r.pc for t, r in zip(tf_trace, ref_trace))}")
print(f"Final state: stack={tf_trace[-1].stack}, halted={tf_trace[-1].halted}")
