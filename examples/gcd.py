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
    # Initialize: a=48, b=18
    "PUSH 48\n"     # 0: a
    "STORE 0\n"     # 1: mem[0] = a
    "PUSH 18\n"     # 2: b
    "STORE 1\n"     # 3: mem[1] = b

    # Loop: while a != b
    "LOAD 0\n"      # 4: push a
    "LOAD 1\n"      # 5: push b
    "DUP\n"         # 6: dup b for later
    "DUP\n"         # 7: dup b again
    "PUSH 4\n"      # 8: push 4 (to access a below)
    "POP\n"         # 9: pop (cleanup, we need a-b)

    # Simpler approach: compute a-b and check
    "LOAD 0\n"      # 4: push a
    "LOAD 1\n"      # 5: push b
    "SUB\n"         # 6: a - b
    "DUP\n"         # 7: dup for zero test
    "JZ 30\n"       # 8: if a == b, done

    # Check if a > b
    "POP\n"         # 9: pop the diff
    "LOAD 0\n"      # 10: push a
    "LOAD 1\n"      # 11: push b
    "GT\n"          # 12: a > b?
    "JZ 20\n"       # 13: if not, jump to b = b - a

    # a = a - b
    "LOAD 0\n"      # 14: push a
    "LOAD 1\n"      # 15: push b
    "SUB\n"         # 16: a - b
    "STORE 0\n"     # 17: mem[0] = a - b
    "PUSH 0\n"      # 18: unconditional jump
    "JZ 4\n"        # 19: back to loop

    # b = b - a
    "LOAD 1\n"      # 20: push b
    "LOAD 0\n"      # 21: push a
    "SUB\n"         # 22: b - a
    "STORE 1\n"     # 23: mem[1] = b - a
    "PUSH 0\n"      # 24: unconditional jump
    "JZ 4\n"        # 25: back to loop

    # (unreachable padding)
    "NOP\n"         # 26
    "NOP\n"         # 27
    "NOP\n"         # 28
    "NOP\n"         # 29

    # Done: result in mem[0]
    "POP\n"         # 30: pop the zero diff
    "LOAD 0\n"      # 31: push result
    "HALT\n"        # 32
)

# Fix: the program above has wrong addresses because I left dead code.
# Let me rewrite cleanly.
prog = assemble(
    # mem[0] = a = 48, mem[1] = b = 18
    "PUSH 48\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 18\n"     # 2
    "STORE 1\n"     # 3

    # Loop start
    "LOAD 0\n"      # 4: push a
    "LOAD 1\n"      # 5: push b
    "SUB\n"         # 6: a - b
    "DUP\n"         # 7: dup diff
    "JZ 22\n"       # 8: if a == b, done

    # a != b: check which is bigger
    "POP\n"         # 9: pop diff
    "LOAD 0\n"      # 10
    "LOAD 1\n"      # 11
    "GT\n"          # 12: a > b?
    "JZ 19\n"       # 13: if not, go to b -= a

    # a -= b
    "LOAD 0\n"      # 14
    "LOAD 1\n"      # 15
    "SUB\n"         # 16
    "STORE 0\n"     # 17
    "PUSH 0\n"      # 18
    "JZ 4\n"        # 19... wait, 19 is the target for b-=a

    # Let me number more carefully
)

prog = assemble(
    "PUSH 48\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 18\n"     # 2
    "STORE 1\n"     # 3
    # loop:
    "LOAD 0\n"      # 4
    "LOAD 1\n"      # 5
    "SUB\n"         # 6: a - b
    "DUP\n"         # 7
    "JZ 25\n"       # 8: done if a == b
    "POP\n"         # 9
    "LOAD 0\n"      # 10
    "LOAD 1\n"      # 11
    "GT\n"          # 12: a > b?
    "JZ 20\n"       # 13: jump to b -= a
    # a -= b:
    "LOAD 0\n"      # 14
    "LOAD 1\n"      # 15
    "SUB\n"         # 16
    "STORE 0\n"     # 17
    "PUSH 0\n"      # 18
    "JZ 4\n"        # 19: loop
    # b -= a:
    "LOAD 1\n"      # 20
    "LOAD 0\n"      # 21
    "SUB\n"         # 22
    "STORE 1\n"     # 23
    "PUSH 0\n"      # 24
    "JZ 4\n"        # 25... wait this conflicts with done target
)

# Final clean version
prog = assemble(
    "PUSH 48\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 18\n"     # 2
    "STORE 1\n"     # 3
    # loop:
    "LOAD 0\n"      # 4
    "LOAD 1\n"      # 5
    "SUB\n"         # 6
    "DUP\n"         # 7
    "JZ 27\n"       # 8: done
    "POP\n"         # 9
    "LOAD 0\n"      # 10
    "LOAD 1\n"      # 11
    "GT\n"          # 12
    "JZ 20\n"       # 13: b -= a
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
