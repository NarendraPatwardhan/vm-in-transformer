"""Test if a number is prime using trial division in the TransformerVM.

Checks divisibility for d = 2, 3, ... up to sqrt(n).
For each d: if n == d * (n / d), then d divides n.
"""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

N = 97

prog = assemble(
    # mem[0] = n, mem[1] = d (current divisor)
    "PUSH 97\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 2\n"      # 2
    "STORE 1\n"     # 3

    # loop: check if d*d > n
    "LOAD 1\n"      # 4
    "DUP\n"         # 5
    "MUL\n"         # 6: d*d
    "LOAD 0\n"      # 7: n
    "GT\n"          # 8: d*d > n?
    "JZ 13\n"       # 9: if no, check divisibility
    # d*d > n: prime
    "PUSH 1\n"      # 10
    "PUSH 0\n"      # 11
    "JZ 35\n"       # 12: halt with 1

    # check divisibility: n mod d == 0?
    "LOAD 0\n"      # 13
    "LOAD 1\n"      # 14
    "DIV\n"         # 15: q = n / d
    "LOAD 1\n"      # 16
    "MUL\n"         # 17: q * d
    "LOAD 0\n"      # 18
    "SUB\n"         # 19: q*d - n (0 if divisible)
    "DUP\n"         # 20
    "JZ 30\n"       # 21: divisible -> not prime

    # next d
    "POP\n"         # 22
    "LOAD 1\n"      # 23
    "PUSH 1\n"      # 24
    "ADD\n"         # 25
    "STORE 1\n"     # 26
    "PUSH 0\n"      # 27
    "JZ 4\n"        # 28: loop back
    "NOP\n"         # 29

    # not prime
    "POP\n"         # 30
    "PUSH 0\n"      # 31
    "PUSH 0\n"      # 32
    "JZ 35\n"       # 33: halt with 0
    "NOP\n"         # 34

    # halt
    "HALT\n"        # 35
)

print(f"=== Is {N} prime? ===\n")

print("Reference Interpreter:")
ref_trace = ref_run(prog, max_steps=5000)
final_ref = ref_trace[-1]
print(f"  Result: {final_ref.stack} ({'PRIME' if final_ref.stack == [1] else 'NOT PRIME'})")
print(f"  Steps: {len(ref_trace) - 1}")

print("\nTransformer VM:")
vm = TransformerVM()
tf_trace = vm.run(prog, max_steps=5000)
final_tf = tf_trace[-1]
print(f"  Result: {final_tf.stack} ({'PRIME' if final_tf.stack == [1] else 'NOT PRIME'})")
print(f"  Steps: {len(tf_trace) - 1}")

print(f"\nCorrect: {final_tf.stack == [1]}")
