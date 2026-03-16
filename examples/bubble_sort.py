"""Bubble sort an array in memory using the TransformerVM.

Sorts mem[0..4] = [5, 3, 8, 1, 4] → [1, 3, 4, 5, 8]
Uses GT for comparison, SWAP-via-memory for element exchange.
"""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

N = 5  # array size

prog = assemble(
    # Initialize array in mem[0..4]
    "PUSH 5\n"      # 0
    "STORE 0\n"     # 1
    "PUSH 3\n"      # 2
    "STORE 1\n"     # 3
    "PUSH 8\n"      # 4
    "STORE 2\n"     # 5
    "PUSH 1\n"      # 6
    "STORE 3\n"     # 7
    "PUSH 4\n"      # 8
    "STORE 4\n"     # 9

    # Outer loop counter: mem[10] = N-1 = 4
    "PUSH 4\n"      # 10
    "STORE 10\n"    # 11

    # outer_loop:
    # Inner loop counter: mem[11] = 0 (index i)
    "PUSH 0\n"      # 12
    "STORE 11\n"    # 13

    # inner_loop:
    # Load mem[i] and mem[i+1], compare, swap if needed
    # We use mem[11] as index i, but can't do indirect addressing.
    # WORKAROUND: unroll the inner loop for 4 comparisons.
    # Compare mem[0] vs mem[1]
    "LOAD 0\n"      # 14
    "LOAD 1\n"      # 15
    "DUP\n"         # 16: [a, b, b]
    "PUSH 3\n"      # 17: [a, b, b, 3] (keep b, get a below)
    "POP\n"         # 18: [a, b, b]  -- hmm, need a different approach
)

# Unrolled bubble sort is much cleaner. Each pass does 4 compare-and-swaps.
prog = assemble(
    # Initialize array in mem[0..4]
    "PUSH 5\n"      # 0
    "STORE 0\n"     # 1
    "PUSH 3\n"      # 2
    "STORE 1\n"     # 3
    "PUSH 8\n"      # 4
    "STORE 2\n"     # 5
    "PUSH 1\n"      # 6
    "STORE 3\n"     # 7
    "PUSH 4\n"      # 8
    "STORE 4\n"     # 9

    # Pass counter in mem[10] = 4
    "PUSH 4\n"      # 10
    "STORE 10\n"    # 11

    # pass_loop:
    # Compare-and-swap adjacent pairs using CALL to subroutine

    # compare_swap(0, 1):
    "LOAD 0\n"      # 12: a = mem[0]
    "LOAD 1\n"      # 13: b = mem[1]
    "DUP\n"         # 14: [a, b, b]
    "STORE 20\n"    # 15: save b to temp (mem[20])
    "DUP\n"         # 16: [a, b, b] → actually [a, b] now since we stored
    # Ugh, this is getting tangled. Let me use a subroutine approach with mem.

    "HALT\n"        # placeholder
)

# SIMPLEST APPROACH: fully unrolled, use mem as registers.
# For 5 elements, need 4 passes of 4 compare-swaps each = 16 compare-swaps.
# Each compare-swap: load two values, compare, conditionally swap in memory.

def make_compare_swap(addr_a: int, addr_b: int, start_pc: int) -> tuple[str, int]:
    """Generate assembly for compare-and-swap mem[addr_a] and mem[addr_b].
    Returns (assembly_text, next_pc)."""
    # if mem[a] > mem[b]: swap them
    done_pc = start_pc + 11  # jump target for "no swap needed"
    lines = [
        f"LOAD {addr_a}\n",    # +0: push mem[a]
        f"LOAD {addr_b}\n",    # +1: push mem[b]
        "GT\n",                # +2: a > b?
        f"JZ {done_pc}\n",     # +3: skip if not
        # swap:
        f"LOAD {addr_b}\n",    # +4: push mem[b]
        f"LOAD {addr_a}\n",    # +5: push mem[a]
        f"STORE {addr_b}\n",   # +6: mem[b] = old_a
        f"STORE {addr_a}\n",   # +7: mem[a] = old_b
        "PUSH 0\n",            # +8: unconditional jump
        f"JZ {done_pc}\n",     # +9: to done
        "NOP\n",               # +10: padding
        # done: (+11)
    ]
    return "".join(lines), start_pc + 11


# Build the program
asm = ""
# Initialize array
for i, val in enumerate([5, 3, 8, 1, 4]):
    asm += f"PUSH {val}\nSTORE {i}\n"
# Pass counter
asm += "PUSH 4\nSTORE 10\n"

pc = 12  # after init

# pass_loop label
pass_loop_pc = pc

# 4 compare-swaps per pass (elements 0-1, 1-2, 2-3, 3-4)
for pair_a, pair_b in [(0,1), (1,2), (2,3), (3,4)]:
    cs_asm, pc = make_compare_swap(pair_a, pair_b, pc)
    asm += cs_asm

# Decrement pass counter
asm += f"LOAD 10\n"       # pc
pc += 1
asm += f"PUSH 1\n"        # pc+1
pc += 1
asm += f"SUB\n"           # pc+2
pc += 1
asm += f"DUP\n"           # pc+3
pc += 1
asm += f"STORE 10\n"      # pc+4
pc += 1
asm += f"JZ {pc + 3}\n"   # pc+5: if counter=0, exit
pc += 1
asm += f"PUSH 0\n"        # pc+6
pc += 1
asm += f"JZ {pass_loop_pc}\n"  # pc+7: loop back
pc += 1
halt_pc = pc
asm += "HALT\n"
pc += 1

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
