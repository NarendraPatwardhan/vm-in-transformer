"""Test if a number is prime using trial division in the TransformerVM.

Uses MUL and DIV to check divisibility: n is prime if no d in [2, sqrt(n)]
divides n evenly. We check: if n == d * (n / d), then d divides n.
"""

from vm.program import assemble
from vm.reference_interpreter import run as ref_run
from transformer.model import TransformerVM

# Test if 97 is prime (it is)
# Algorithm: try dividing by 2, 3, 4, ... up to sqrt(97) ≈ 9
# For each d: if n - d * (n / d) == 0, not prime.
# mem[0] = n, mem[1] = d (current divisor), mem[2] = result (1=prime, 0=not)

prog = assemble(
    # Init
    "PUSH 97\n"     # 0: n = 97
    "STORE 0\n"     # 1
    "PUSH 2\n"      # 2: d = 2 (first divisor to try)
    "STORE 1\n"     # 3
    "PUSH 1\n"      # 4: assume prime
    "STORE 2\n"     # 5

    # loop: check if d * d > n (if so, done — it's prime)
    "LOAD 1\n"      # 6: push d
    "LOAD 1\n"      # 7: push d
    "MUL\n"         # 8: d * d
    "LOAD 0\n"      # 9: push n
    "GT\n"          # 10: (d*d) > n? — wait, GT pops (d*d, n), pushes 1 if n > d*d
    # Actually GT(a, b) = 1 if a > b. Stack after MUL: [d*d]. LOAD 0: [d*d, n].
    # GT pops n then d*d: a=d*d, b=n → pushes 1 if d*d > n.
    "JZ 14\n"       # 11: if d*d <= n, continue checking
    "PUSH 0\n"      # 12: unconditional jump to done
    "JZ 33\n"       # 13: done (prime)

    # Check if d divides n: n - d * (n / d) == 0?
    "LOAD 0\n"      # 14: push n
    "LOAD 1\n"      # 15: push d
    "DIV\n"         # 16: n / d (integer)
    "LOAD 1\n"      # 17: push d
    "MUL\n"         # 18: d * (n / d)
    "LOAD 0\n"      # 19: push n
    "SUB\n"         # 20: d*(n/d) - n ... wait, need n - d*(n/d)
    # Stack: [d*(n/d), n]. SUB pops n then d*(n/d): a = d*(n/d), b = n
    # result = a - b = d*(n/d) - n. If divisible, this is 0.
    "DUP\n"         # 21
    "JZ 28\n"       # 22: if remainder == 0, not prime

    # d doesn't divide n, try next d
    "POP\n"         # 23: pop remainder
    "LOAD 1\n"      # 24: push d
    "PUSH 1\n"      # 25
    "ADD\n"         # 26: d + 1
    "STORE 1\n"     # 27: mem[1] = d + 1
    "PUSH 0\n"      # 28... conflict with "not prime" target

    # Renumber to avoid conflicts
)

# Clean version
prog = assemble(
    "PUSH 97\n"     # 0
    "STORE 0\n"     # 1: mem[0] = n
    "PUSH 2\n"      # 2
    "STORE 1\n"     # 3: mem[1] = d

    # loop:
    "LOAD 1\n"      # 4: d
    "LOAD 1\n"      # 5: d
    "MUL\n"         # 6: d*d
    "LOAD 0\n"      # 7: n
    "GT\n"          # 8: d*d > n?
    "JZ 13\n"       # 9: if no, check divisibility
    # d*d > n → prime
    "PUSH 1\n"      # 10: result = 1 (prime)
    "PUSH 0\n"      # 11
    "JZ 30\n"       # 12: jump to halt

    # check divisibility: n mod d == 0?
    "LOAD 0\n"      # 13: n
    "LOAD 1\n"      # 14: d
    "DIV\n"         # 15: q = n / d
    "LOAD 1\n"      # 16: d
    "MUL\n"         # 17: q * d
    "LOAD 0\n"      # 18: n
    "SUB\n"         # 19: q*d - n (= 0 if divisible)
    "DUP\n"         # 20
    "JZ 27\n"       # 21: if divisible, not prime

    # not divisible, increment d
    "POP\n"         # 22
    "LOAD 1\n"      # 23
    "PUSH 1\n"      # 24
    "ADD\n"         # 25: d + 1
    "STORE 1\n"     # 26
    "PUSH 0\n"      # 27... conflict again!
)

# Properly numbered
prog = assemble(
    "PUSH 97\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 2\n"      # 2
    "STORE 1\n"     # 3

    # loop:
    "LOAD 1\n"      # 4
    "DUP\n"         # 5
    "MUL\n"         # 6: d*d
    "LOAD 0\n"      # 7: n
    "GT\n"          # 8: d*d > n?
    "JZ 13\n"       # 9
    "PUSH 1\n"      # 10: prime!
    "PUSH 0\n"      # 11
    "JZ 32\n"       # 12: halt with 1

    # check divisibility
    "LOAD 0\n"      # 13: n
    "LOAD 1\n"      # 14: d
    "DIV\n"         # 15: n/d
    "LOAD 1\n"      # 16: d
    "MUL\n"         # 17: (n/d)*d
    "LOAD 0\n"      # 18: n
    "SUB\n"         # 19: (n/d)*d - n
    "DUP\n"         # 20
    "JZ 28\n"       # 21: divisible → not prime

    # next d
    "POP\n"         # 22
    "LOAD 1\n"      # 23
    "PUSH 1\n"      # 24
    "ADD\n"         # 25
    "STORE 1\n"     # 26
    "PUSH 0\n"      # 27
    "JZ 4\n"        # 28... conflict!
)

# OK, let me just add padding to avoid the conflict.
prog = assemble(
    "PUSH 97\n"     # 0
    "STORE 0\n"     # 1
    "PUSH 2\n"      # 2
    "STORE 1\n"     # 3

    # loop:
    "LOAD 1\n"      # 4
    "DUP\n"         # 5
    "MUL\n"         # 6: d*d
    "LOAD 0\n"      # 7: n
    "GT\n"          # 8: d*d > n?
    "JZ 13\n"       # 9
    "PUSH 1\n"      # 10: prime!
    "PUSH 0\n"      # 11
    "JZ 35\n"       # 12: halt with 1

    # check divisibility
    "LOAD 0\n"      # 13
    "LOAD 1\n"      # 14
    "DIV\n"         # 15
    "LOAD 1\n"      # 16
    "MUL\n"         # 17
    "LOAD 0\n"      # 18
    "SUB\n"         # 19: (n/d)*d - n
    "DUP\n"         # 20
    "JZ 30\n"       # 21: divisible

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
    "POP\n"         # 30: pop remainder
    "PUSH 0\n"      # 31: result = 0
    "PUSH 0\n"      # 32
    "JZ 35\n"       # 33: halt with 0
    "NOP\n"         # 34

    # halt
    "HALT\n"        # 35
)

N = 97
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
