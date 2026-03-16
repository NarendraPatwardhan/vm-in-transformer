"""Compute sum(1..N) using the TransformerVM with loops and memory."""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

# Compute 5! = 120
# mem[0] = accumulator, mem[1] = counter
prog = assemble(
    # Initialize
    "PUSH 1\n"     # 0: initial accumulator = 1
    "STORE 0\n"    # 1: mem[0] = 1
    "PUSH 5\n"     # 2: N = 5
    "STORE 1\n"    # 3: mem[1] = 5
    # Loop: acc *= counter, counter--
    "LOAD 0\n"     # 4: push acc
    "LOAD 1\n"     # 5: push counter
    # Multiply acc * counter using repeated addition
    # This is too complex for our simple VM without MUL.
    # Let's compute a simpler factorial using a different approach.
    "HALT\n"       # placeholder
)

# Simpler: compute sum 1+2+3+4+5 = 15 instead (demonstrates loops + arithmetic)
prog = assemble(
    "PUSH 0\n"     # 0: accumulator = 0
    "STORE 0\n"    # 1: mem[0] = 0 (sum)
    "PUSH 5\n"     # 2: counter = 5
    # Loop
    "DUP\n"        # 3: dup counter
    "LOAD 0\n"     # 4: push sum
    "ADD\n"        # 5: sum + counter
    "STORE 0\n"    # 6: mem[0] = new sum
    # Decrement counter
    "PUSH 1\n"     # 7
    "SUB\n"        # 8: counter--
    "DUP\n"        # 9: dup for test
    "JZ 13\n"      # 10: if 0, exit
    "PUSH 0\n"     # 11
    "JZ 3\n"       # 12: unconditional jump to loop
    "POP\n"        # 13: pop the 0 from JZ test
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
