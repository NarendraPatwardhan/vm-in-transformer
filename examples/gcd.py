"""Compute GCD using the Euclidean algorithm with the TransformerVM.

GCD(a, b) via repeated subtraction:
  while a != b:
    if a > b: a = a - b
    else: b = b - a
  return a
"""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

prog = assemble(
    # mem[0] = a = 48, mem[1] = b = 18
    "PUSH 48\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 18\n"     # 2
    "STORE 1\n"     # 3
    # loop:
    "LOAD 0\n"      # 4
    "LOAD 1\n"      # 5
    "SUB\n"         # 6: a - b
    "DUP\n"         # 7
    "JZ 27\n"       # 8: done if a == b
    "POP\n"         # 9
    "LOAD 0\n"      # 10
    "LOAD 1\n"      # 11
    "GT\n"          # 12: a > b?
    "JZ 20\n"       # 13: if not, go to b -= a
    # a -= b
    "LOAD 0\n"      # 14
    "LOAD 1\n"      # 15
    "SUB\n"         # 16
    "STORE 0\n"     # 17
    "PUSH 0\n"      # 18
    "JZ 4\n"        # 19: loop
    # b -= a
    "LOAD 1\n"      # 20
    "LOAD 0\n"      # 21
    "SUB\n"         # 22
    "STORE 1\n"     # 23
    "PUSH 0\n"      # 24
    "JZ 4\n"        # 25: loop
    "NOP\n"         # 26: padding
    # done:
    "POP\n"         # 27: pop zero diff
    "LOAD 0\n"      # 28
    "HALT\n"        # 29
)

print("=== GCD(48, 18) ===")

print("\nReference Interpreter:")
ref_trace = ref_run(prog, max_steps=500)
final_ref = ref_trace[-1]
print(f"  Result: {final_ref.stack}")
print(f"  Steps: {len(ref_trace) - 1}")

print("\nTransformer VM:")
vm = TransformerVM()
tf_trace = vm.run(prog, max_steps=500)
final_tf = tf_trace[-1]
print(f"  Result: {final_tf.stack}")
print(f"  Steps: {len(tf_trace) - 1}")

print(f"\nCorrect: {final_tf.stack == [6]}")
print(f"Traces match: {len(tf_trace) == len(ref_trace)}")
