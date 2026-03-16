# A Computer Inside a Transformer

We built a virtual machine whose entire interpreter — fetch, decode, execute, write-back — lives inside transformer weight matrices. No training. No gradient descent. Every weight is mathematically constructed so that a single forward pass through 10 transformer layers executes one VM instruction. Loop the transformer, and it runs arbitrary programs.

This is a working implementation inspired by [Percepta's "Can LLMs Be Computers?"](https://www.percepta.ai/blog/can-llms-be-computers) and the theoretical foundations from [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196) (Giannou et al., 2023).

## What it does

```
PUSH 3       →  stack: [3]
PUSH 4       →  stack: [3, 4]
ADD          →  stack: [7]
HALT         →  done
```

Every step of this execution happens through matrix multiplications, ReLU activations, and softmax attention — the same operations that power GPT and Claude. There is zero Python logic in the execution path. The transformer's weights *are* the interpreter.

The VM supports 11 instructions (PUSH, POP, ADD, SUB, DUP, SWAP, LOAD, STORE, JZ, NOP, HALT), has a 16-deep stack, 16 memory cells, and can run programs up to 32 instructions long. It correctly executes loops, conditionals, and memory operations. We verified it against a reference interpreter on programs including Fibonacci (103 steps) and countdown loops.

## The core idea

A transformer processes a matrix `X` of shape `(D, N)` — D-dimensional vectors for each of N positions. If we encode the entire VM state (stack, memory, program, program counter, stack pointer) as such a matrix, then each transformer layer can read and modify specific parts of that state through attention and MLP operations.

The key constraint: **weights are fixed, not learned.** We don't train the model on examples of program execution. Instead, we mathematically construct `W_K`, `W_Q`, `W_V` (attention) and `W1`, `b1`, `W2`, `b2` (MLP) matrices that implement each step of instruction execution. This is weight *compilation*, not weight *training*.

## How the state is encoded

The VM state is a `(100, 68)` matrix. Each of the 68 columns represents one "slot":

```
Columns 0-3:    Scratch (intermediate computation workspace)
Columns 4-19:   Stack (16 cells, one column per stack position)
Columns 20-35:  Memory (16 cells)
Columns 36-67:  Program (32 instruction slots)
```

Each column is a 100-dimensional vector carrying:

```
dim 0:       value (the integer data payload)
dims 1-4:    type tag (one-hot: scratch / stack / memory / instruction)
dims 5-8:    opcode (4-bit +1/-1 binary encoding)
dims 9-16:   operand (8-bit +1/-1 binary encoding)
dim 17:      SP flag (1.0 if this column is the current stack top)
dim 18:      PC flag (1.0 if this column is the current program counter)
dims 19-25:  positional encoding (7-bit binary, +1/-1)
dims 26-99:  scratch fields (fetched data, decoded flags, computed results, pointers)
```

The positional encoding uses binary representation: bit `k` of position `i` maps to `+1` if set, `-1` if unset. This gives every column a unique 7-bit identity vector with the property that `dot(pe_i, pe_i) = 7` and `dot(pe_i, pe_j) <= 5` for `i != j`. Combined with high-temperature softmax, this enables exact position selection.

## The 10-layer pipeline

One forward pass through all 10 layers executes one instruction:

### Layer 0 — Fetch (Attention)

Two attention heads broadcast data from flagged columns to all columns:

**Head 0** reads the instruction at PC. The key reads `PC_FLAG` (only the PC column has a nonzero key), the query reads the type tag sum (constant 1 for all columns, ensuring all queries are active), and the value copies the opcode, operand, and positional encoding. After high-temperature softmax, all columns receive the current instruction's data.

**Head 1** does the same for the SP-flagged column, broadcasting the stack pointer's positional encoding and the stack top value.

The trick for "all attend to one flagged column": `K` projects `PC_FLAG` with a large weight (50), `Q` projects the sum of type-tag bits (always 1) with equal weight. The score for the PC column is `50 * 50 = 2500`; for all others it's `0`. Softmax at temperature 50 concentrates all attention on the PC column.

### Layer 1 — Decode (MLP)

Maps the 4-bit fetched opcode to an 11-dimensional one-hot instruction flag vector.

Each opcode value `v` has a unique +1/-1 bit pattern `p_v`. For each instruction, one hidden unit computes `dot(fetched_opcode, p_v) - threshold`. Since `dot(p_v, p_v) = 4` and the maximum mismatch dot product is 2, a threshold of 3 cleanly separates the matching instruction (activation = 1) from all others (activation = 0).

### Layer 2 — Compute Derived Pointers (MLP)

Computes positional encodings for positions the later layers need to access:

- **SP-1 pointer**: For ADD/SUB/SWAP, we need the column below the stack top. This uses a lookup table — 17 hidden units (one per possible SP position including the empty-stack sentinel), each matching `SP_PTR` via dot product and outputting the positional encoding of the position one below.
- **Memory address pointer**: For LOAD/STORE, converts the fetched operand bits into the positional encoding of the target memory column. Another lookup: 16 units matching operand patterns.

### Layer 3 — Read Values (Attention)

Two pointer-selective attention heads read from computed positions:

**Head 0**: Queries read from `SP_M1_PTR` (computed in layer 2), keys read positional encodings. The stack-second value gets copied to `DIM_STACK_SEC_VAL`.

**Head 1**: Same pattern using `OPERAND_PTR` to read the memory value for LOAD/STORE.

### Layer 4 — Execute (MLP)

The heart of the VM. Computes instruction results using **S-gated ReLU circuits**.

The fundamental operation is `flag * value` — compute a value only when a specific instruction is active. Since a single ReLU layer can't multiply two of its inputs, we use the **S-gating trick**:

```
h_pos = ReLU(S * flag + value - S)
h_neg = ReLU(S * flag - value - S)
output = h_pos - h_neg
```

When `flag = 1`: `h_pos = ReLU(value) = value` for `value > 0`, `h_neg = ReLU(-value)` → `output = value`.
When `flag = 0`: both hidden units see `ReLU(value - 1000)` and `ReLU(-value - 1000)`, both zero for `|value| < 1000` → `output = 0`.

This S-gating is used for every instruction: ADD computes `flag_ADD * (stack_sec + stack_top)`, PUSH computes `flag_PUSH * operand_value`, etc. Each instruction uses 2 hidden units per output value. The operand decode (for PUSH) is a linear function of the +1/-1 operand bits: `value = 0.5*b0 + 1*b1 + 2*b2 + ... + 64*b7 + 127.5`.

The **zero test** for JZ uses a triangular bump: `is_zero(x) = ReLU(x+1) - 2*ReLU(x) + ReLU(x-1)`, which equals 1 when `x = 0` and 0 for any other integer.

### Layer 5 — Compute New Pointers (MLP)

Determines where SP and PC should move after this instruction. Uses instruction-gated lookup tables: for each possible SP position and each instruction class (+1/-1/0 delta), a hidden unit fires when both the current SP matches AND the right instruction flag is set, outputting the positional encoding of the new SP position.

For JZ, there are three cases handled by separate hidden-unit groups: non-JZ instructions always increment PC; JZ-with-zero jumps to the operand target; JZ-without-zero increments PC. The zero test result and instruction flag are combined in the activation threshold.

### Layers 6-7 — Write Values (Two MLP layers)

The hardest part. The transformer needs to write a computed result to a computed column position. This is "write to address X" — a fundamental operation for any computer, but deeply unnatural for a transformer.

**The problem**: an MLP applies the same function to every column independently. To write RESULT to a specific column, each column must independently determine "am I the write target?" and conditionally modify its own value. This requires comparing two dimensions of the *same* column vector (a quadratic form), which a single linear+ReLU layer cannot compute.

**Layer 6 — Per-bit matching**: Decomposes the quadratic dot product into per-bit comparisons:

```
For each bit b of the positional encoding:
  agree_b = ReLU(pos_enc[b] + target_ptr[b] - 1)     →  1 if both +1
  disagree_b = ReLU(-pos_enc[b] - target_ptr[b] - 1)  →  1 if both -1
  match_count += agree_b + disagree_b
```

When `pos_enc = target_ptr`: match_count = 7 (all bits match). When they differ by even one bit: match_count <= 6. This integer gap enables clean thresholding.

**Layer 7 — S-gated value writes**: Uses the match count from layer 6 as the gate, scaled by S=1000:

```
h_pos = ReLU(S * match_count + S * flag_sum + (RESULT - old_VALUE) - S * 7.5)
h_neg = ReLU(S * match_count + S * flag_sum - (RESULT - old_VALUE) - S * 7.5)
output = 0.5 * (h_pos - h_neg)
```

When match_count = 7 AND flag = 1: the gate opens (inner value = 500 + delta), and the output is `RESULT - old_VALUE`. Since the MLP is residual (`X_new = X + output`), the column's value becomes `old_VALUE + (RESULT - old_VALUE) = RESULT`. When match_count <= 6 OR flag = 0: the gate stays shut (inner value <= -500), output is 0.

### Layer 8 — Write Flags (MLP)

Updates the SP and PC flags using the same dual-dot-product matching — no S-gating needed since flags are always 0 or 1:

```
h_clear = ReLU(dot(pos_enc, pe_c) + dot(old_ptr, pe_c) - 13.5)  →  0.5 if I was the old flag
h_set   = ReLU(dot(pos_enc, pe_c) + dot(new_ptr, pe_c) - 13.5)  →  0.5 if I am the new flag
```

W2 scales clear by -2 (subtract 1) and set by +2 (add 1). The old flag gets cleared, the new one gets set, all in one residual MLP pass.

### Layer 9 — Cleanup (MLP)

Zeros all 74 scratch dimensions to prepare for the next instruction cycle. For each scratch dimension `d`, two hidden units decompose the value: `h_pos = ReLU(x)`, `h_neg = ReLU(-x)`. The output `-h_pos + h_neg = -x` cancels the residual, leaving zero.

## Running it

```bash
uv sync
uv run python -m examples.countdown    # Count 5 → 0
uv run python -m examples.fibonacci    # Compute fib(8) = 21
uv run python -m examples.sum_series   # Compute 1+2+3+4+5 = 15
```

## Testing

```bash
uv run pytest tests/ -v
```

36 tests covering:
- Reference interpreter correctness (all 11 instructions)
- Encoding round-trips (VMState to tensor and back)
- Positional encoding properties (self-dot = 7, off-diagonal <= 5)
- Attention position selection (pointer-based column access)
- ReLU arithmetic circuits (add, subtract, zero test)
- End-to-end integration (transformer output matches reference interpreter step-by-step)

## What this proves (and what it doesn't)

**It proves** that a standard transformer architecture (attention + ReLU MLP + residual connections) is expressive enough to implement an arbitrary program interpreter. Every weight matrix has an analytical, human-readable construction. The transformer is not a black box — we know exactly what each layer does and why.

**It doesn't prove** that this is practical. A native WASM runtime executes millions of instructions per second; our transformer processes one instruction per forward pass at the cost of multiplying 100x68 matrices through 10 layers. The value is theoretical: it demonstrates that the computational universality of transformers isn't just an abstract theorem — you can actually build it and watch it run Fibonacci.

## Prior work

- [Can LLMs Be Computers?](https://www.percepta.ai/blog/can-llms-be-computers) (Percepta, 2026) — the inspiration. Proposes compiling a WASM interpreter into transformer weights with 2D attention heads.
- [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196) (Giannou et al., 2023) — the theoretical foundation. Proves that looped transformers with hardcoded weights can simulate arbitrary Turing machines.
