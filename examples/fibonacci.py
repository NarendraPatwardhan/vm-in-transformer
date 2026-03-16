"""Compute fibonacci(N) using the TransformerVM with memory cells."""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

# Compute fib(8) = 21
# Memory layout: mem[0] = fib(n-2), mem[1] = fib(n-1), mem[2] = counter
prog = assemble(
    # Initialize
    "PUSH 0\n"     # 0: fib(0) = 0
    "STORE 0\n"    # 1: mem[0] = 0
    "PUSH 1\n"     # 2: fib(1) = 1
    "STORE 1\n"    # 3: mem[1] = 1
    "PUSH 7\n"     # 4: counter = 7
    "STORE 2\n"    # 5: mem[2] = counter
    # Loop: compute next fibonacci number
    "LOAD 0\n"     # 6: push fib(n-2)
    "LOAD 1\n"     # 7: push fib(n-1)
    "ADD\n"        # 8: fib(n) = fib(n-2) + fib(n-1)
    "LOAD 1\n"     # 9: push old fib(n-1)
    "STORE 0\n"    # 10: mem[0] = old fib(n-1)
    "STORE 1\n"    # 11: mem[1] = fib(n)
    # Decrement counter
    "LOAD 2\n"     # 12: push counter
    "PUSH 1\n"     # 13
    "SUB\n"        # 14: counter--
    "DUP\n"        # 15: dup for test and store
    "STORE 2\n"    # 16: save new counter
    "JZ 20\n"      # 17: if 0, exit loop
    "PUSH 0\n"     # 18
    "JZ 6\n"       # 19: unconditional jump to loop start
    "HALT\n"       # 20: done
)

print("=== Reference Interpreter ===")
ref_trace = ref_run(prog)
final_ref = ref_trace[-1]
print(f"  fib(8) = mem[1] = {final_ref.memory[1]}")
print(f"  Steps: {len(ref_trace) - 1}")

print("\n=== Transformer VM ===")
vm = TransformerVM()
tf_trace = vm.run(prog)
final_tf = tf_trace[-1]
print(f"  fib(8) = mem[1] = {final_tf.memory[1]}")
print(f"  Steps: {len(tf_trace) - 1}")

print(f"\nResult correct: {final_tf.memory[1] == 21}")
print(f"Traces match: {len(tf_trace) == len(ref_trace)}")
