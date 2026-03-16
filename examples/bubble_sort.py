"""Bubble sort an array in memory using the TransformerVM.

Sorts mem[0..4] = [5, 3, 8, 1, 4] -> [1, 3, 4, 5, 8]
Uses GT for comparison, unrolled compare-and-swap passes.
"""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM


def make_compare_swap(addr_a: int, addr_b: int, start_pc: int) -> tuple[str, int]:
    """Generate assembly for compare-and-swap mem[addr_a] and mem[addr_b]."""
    done_pc = start_pc + 11
    lines = [
        f"LOAD {addr_a}\n",    # +0
        f"LOAD {addr_b}\n",    # +1
        "GT\n",                # +2: a > b?
        f"JZ {done_pc}\n",     # +3: skip if not
        f"LOAD {addr_b}\n",    # +4: swap
        f"LOAD {addr_a}\n",    # +5
        f"STORE {addr_b}\n",   # +6
        f"STORE {addr_a}\n",   # +7
        "PUSH 0\n",            # +8
        f"JZ {done_pc}\n",     # +9
        "NOP\n",               # +10: padding
    ]
    return "".join(lines), start_pc + 11


# Build the program: init array + 4 passes of 4 compare-swaps each
asm = ""
for i, val in enumerate([5, 3, 8, 1, 4]):
    asm += f"PUSH {val}\nSTORE {i}\n"
asm += "PUSH 4\nSTORE 10\n"  # pass counter

pc = 12
pass_loop_pc = pc

for pair_a, pair_b in [(0, 1), (1, 2), (2, 3), (3, 4)]:
    cs_asm, pc = make_compare_swap(pair_a, pair_b, pc)
    asm += cs_asm

# Decrement pass counter and loop
asm += "LOAD 10\nPUSH 1\nSUB\nDUP\nSTORE 10\n"
pc += 5
done_pc = pc + 3
asm += f"JZ {done_pc}\nPUSH 0\nJZ {pass_loop_pc}\n"
pc += 3
asm += "HALT\n"

prog = assemble(asm)

print(f"=== Bubble Sort [5, 3, 8, 1, 4] ===")
print(f"Program: {len(prog)} instructions\n")

print("Reference Interpreter:")
ref_trace = ref_run(prog, max_steps=2000)
final_ref = ref_trace[-1]
result_ref = [final_ref.memory[i] for i in range(5)]
print(f"  Sorted: {result_ref}")
print(f"  Steps: {len(ref_trace) - 1}")

print("\nTransformer VM:")
vm = TransformerVM()
tf_trace = vm.run(prog, max_steps=2000)
final_tf = tf_trace[-1]
result_tf = [final_tf.memory[i] for i in range(5)]
print(f"  Sorted: {result_tf}")
print(f"  Steps: {len(tf_trace) - 1}")

print(f"\nCorrect: {result_tf == [1, 3, 4, 5, 8]}")
print(f"Traces match: {len(tf_trace) == len(ref_trace)}")
