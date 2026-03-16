"""Compute sum(1..N) using the TransformerVM with loops and memory."""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

# Compute 1+2+3+4+5 = 15
# mem[0] = accumulator
prog = assemble(
    "PUSH 0\n"     # 0: accumulator = 0
    "STORE 0\n"    # 1: mem[0] = 0
    "PUSH 5\n"     # 2: counter = 5
    # loop:
    "DUP\n"        # 3: dup counter
    "LOAD 0\n"     # 4: push sum
    "ADD\n"        # 5: sum + counter
    "STORE 0\n"    # 6: mem[0] = new sum
    # decrement counter
    "PUSH 1\n"     # 7
    "SUB\n"        # 8: counter--
    "DUP\n"        # 9: dup for test
    "JZ 13\n"      # 10: if 0, exit
    "PUSH 0\n"     # 11
    "JZ 3\n"       # 12: loop
    "POP\n"        # 13: pop the 0
    "HALT\n"       # 14
)

print("=== Computing sum(1..5) = 15 ===")

print("\nReference Interpreter:")
ref_trace = ref_run(prog)
final_ref = ref_trace[-1]
print(f"  sum = mem[0] = {final_ref.memory[0]}")
print(f"  Steps: {len(ref_trace) - 1}")

print("\nTransformer VM:")
vm = TransformerVM()
tf_trace = vm.run(prog)
final_tf = tf_trace[-1]
print(f"  sum = mem[0] = {final_tf.memory[0]}")
print(f"  Steps: {len(tf_trace) - 1}")

print(f"\nResult correct: {final_tf.memory[0] == 15}")
