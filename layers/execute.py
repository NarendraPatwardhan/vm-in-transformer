"""Construct weights for the execute pipeline (layers 2-5).

Layer 2 (MLP): Compute derived pointers (SP-1, memory address) via lookup tables.
Layer 3 (Attention): Read stack[SP-1] and memory[operand] using pointer attention.
Layer 4 (MLP): Execute linear instructions (ADD, SUB, PUSH, etc.) and prepare
               MUL/DIV/GT intermediates.
Layer 5 (MLP): Execute nonlinear instructions (MUL squaring, DIV, GT threshold).
"""

import torch
from vm.isa import Opcode
from transformer.config import (
    D_MODEL, HEAD_DIM, N_POS_BITS, N_OPERAND_BITS,
    DIM_VALUE, DIM_TYPE, N_TYPE,
    DIM_POS_ENC, DIM_SP_FLAG,
    DIM_SP_PTR, DIM_STACK_TOP_VAL, DIM_STACK_SEC_VAL,
    DIM_INSTR_FLAGS, N_INSTR_FLAGS,
    DIM_RESULT, DIM_RESULT2,
    DIM_JUMP_FLAG, DIM_ZERO_TEST, DIM_SP_DELTA,
    DIM_MEM_VAL, DIM_FETCHED_OPERAND, DIM_FETCHED_VALUE,
    DIM_OPERAND_PTR, DIM_PC_PTR,
    DIM_MUL_SUM, DIM_MUL_DIFF, DIM_GT_DIFF, DIM_RET_ADDR,
    STACK_OFFSET, MEMORY_OFFSET, N_STACK, N_MEMORY,
    SCRATCH_OFFSET, N_SCRATCH, PROGRAM_OFFSET,
)
from transformer.encoding import binary_pos_encoding


def make_compute_pointers_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 2 MLP: Compute SP-1 pointer and operand→memory pointer via lookups."""
    from transformer.config import DIM_SP_M1_PTR

    # SP positions: sentinel (STACK_OFFSET-1) + stack columns
    sp_columns = [STACK_OFFSET - 1] + [STACK_OFFSET + si for si in range(N_STACK)]
    n_sp_positions = len(sp_columns)
    n_mem = N_MEMORY

    hidden = n_sp_positions + n_mem
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    # SP-1 lookup
    for h_idx, sp_col in enumerate(sp_columns):
        sp_pe = binary_pos_encoding(sp_col)
        for b in range(N_POS_BITS):
            W1[h_idx, DIM_SP_PTR + b] = sp_pe[b]
        b1[h_idx] = -(N_POS_BITS - 1)

        sp_m1_col = max(sp_col - 1, STACK_OFFSET - 1)
        sp_m1_pe = binary_pos_encoding(sp_m1_col)
        for b in range(N_POS_BITS):
            W2[DIM_SP_M1_PTR + b, h_idx] = sp_m1_pe[b]

    # Operand → memory pointer lookup
    for addr in range(n_mem):
        h = n_sp_positions + addr
        from vm.isa import encode_operand
        op_enc = encode_operand(addr)
        for b_idx in range(N_OPERAND_BITS):
            W1[h, DIM_FETCHED_OPERAND + b_idx] = float(op_enc[b_idx])
        b1[h] = -(N_OPERAND_BITS - 1)

        mem_col = MEMORY_OFFSET + addr
        mem_pe = binary_pos_encoding(mem_col)
        for b in range(N_POS_BITS):
            W2[DIM_OPERAND_PTR + b, h] = mem_pe[b]

    return W1, b1, W2, b2


def make_read_values_weights() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Layer 3 attention: Read stack[SP-1] and memory[operand]."""
    from transformer.config import DIM_SP_M1_PTR

    # Head 0: read stack[SP-1]
    W_K0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_K0[i, DIM_POS_ENC + i] = 1.0
    W_Q0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_Q0[i, DIM_SP_M1_PTR + i] = 1.0
    W_V0 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V0[DIM_STACK_SEC_VAL, DIM_VALUE] = 1.0

    # Head 1: read memory[operand]
    W_K1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_K1[i, DIM_POS_ENC + i] = 1.0
    W_Q1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_Q1[i, DIM_OPERAND_PTR + i] = 1.0
    W_V1 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V1[DIM_MEM_VAL, DIM_VALUE] = 1.0

    return W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1


def make_execute_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 4 MLP: Execute linear instructions + prepare nonlinear intermediates.

    Linear instructions (ADD, SUB, PUSH, POP, DUP, SWAP, LOAD, STORE, JZ, CALL, RET)
    are fully computed here.

    For MUL: computes intermediates DIM_MUL_SUM = a+b, DIM_MUL_DIFF = a-b.
    For GT:  computes DIM_GT_DIFF = a-b.
    For DIV: computes DIM_MUL_SUM = a (numerator), DIM_MUL_DIFF = b (denominator).
    The actual squaring/division happens in layer 5.
    """
    S = 1000.0

    hidden = 120  # generous allocation
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    h = 0

    def _gate(h_idx, flag_opcode, input_dims, output_dim, bias_val=0.0):
        """S-gated linear computation: output += flag * (linear_combo + bias)."""
        flag_dim = DIM_INSTR_FLAGS + flag_opcode.value
        W1[h_idx, flag_dim] = S
        for dim, w in input_dims:
            W1[h_idx, dim] = w
        b1[h_idx] = bias_val - S

        W1[h_idx + 1, flag_dim] = S
        for dim, w in input_dims:
            W1[h_idx + 1, dim] = -w
        b1[h_idx + 1] = -bias_val - S

        W2[output_dim, h_idx] = 1.0
        W2[output_dim, h_idx + 1] = -1.0
        return h_idx + 2

    # Operand decode weights
    op_weights = [(DIM_FETCHED_OPERAND + k, 2.0**(k-1)) for k in range(N_OPERAND_BITS)]
    op_bias = sum(2.0**(k-1) for k in range(N_OPERAND_BITS))

    # ── PUSH ──
    h = _gate(h, Opcode.PUSH, op_weights, DIM_RESULT, op_bias)
    h = _gate(h, Opcode.PUSH, [], DIM_SP_DELTA, 1.0)

    # ── POP ──
    h = _gate(h, Opcode.POP, [], DIM_SP_DELTA, -1.0)

    # ── ADD ──
    h = _gate(h, Opcode.ADD, [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, 1.0)], DIM_RESULT)
    h = _gate(h, Opcode.ADD, [], DIM_SP_DELTA, -1.0)

    # ── SUB ──
    h = _gate(h, Opcode.SUB, [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, -1.0)], DIM_RESULT)
    h = _gate(h, Opcode.SUB, [], DIM_SP_DELTA, -1.0)

    # ── DUP ──
    h = _gate(h, Opcode.DUP, [(DIM_STACK_TOP_VAL, 1.0)], DIM_RESULT)
    h = _gate(h, Opcode.DUP, [], DIM_SP_DELTA, 1.0)

    # ── SWAP ──
    h = _gate(h, Opcode.SWAP, [(DIM_STACK_SEC_VAL, 1.0)], DIM_RESULT)
    h = _gate(h, Opcode.SWAP, [(DIM_STACK_TOP_VAL, 1.0)], DIM_RESULT2)

    # ── LOAD ──
    h = _gate(h, Opcode.LOAD, [(DIM_MEM_VAL, 1.0)], DIM_RESULT)
    h = _gate(h, Opcode.LOAD, [], DIM_SP_DELTA, 1.0)

    # ── STORE ──
    h = _gate(h, Opcode.STORE, [], DIM_SP_DELTA, -1.0)

    # ── JZ: zero test + SP_DELTA=-1 ──
    flag_jz_dim = DIM_INSTR_FLAGS + Opcode.JZ.value
    W1[h, flag_jz_dim] = S
    W1[h, DIM_STACK_TOP_VAL] = 1.0
    b1[h] = 1.0 - S
    W1[h+1, flag_jz_dim] = S
    W1[h+1, DIM_STACK_TOP_VAL] = 1.0
    b1[h+1] = -S
    W1[h+2, flag_jz_dim] = S
    W1[h+2, DIM_STACK_TOP_VAL] = 1.0
    b1[h+2] = -1.0 - S
    W2[DIM_ZERO_TEST, h] = 1.0
    W2[DIM_ZERO_TEST, h+1] = -2.0
    W2[DIM_ZERO_TEST, h+2] = 1.0
    h += 3
    h = _gate(h, Opcode.JZ, [], DIM_SP_DELTA, -1.0)

    # ── GT: prepare diff = sec - top (result computed in layer 5) ──
    h = _gate(h, Opcode.GT, [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, -1.0)], DIM_GT_DIFF)
    h = _gate(h, Opcode.GT, [], DIM_SP_DELTA, -1.0)

    # ── MUL: prepare sum=a+b, diff=a-b (squaring in layer 5) ──
    h = _gate(h, Opcode.MUL, [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, 1.0)], DIM_MUL_SUM)
    h = _gate(h, Opcode.MUL, [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, -1.0)], DIM_MUL_DIFF)
    h = _gate(h, Opcode.MUL, [], DIM_SP_DELTA, -1.0)

    # ── DIV: store numerator and denominator for layer 5 ──
    h = _gate(h, Opcode.DIV, [(DIM_STACK_SEC_VAL, 1.0)], DIM_MUL_SUM)   # a
    h = _gate(h, Opcode.DIV, [(DIM_STACK_TOP_VAL, 1.0)], DIM_MUL_DIFF)  # b
    h = _gate(h, Opcode.DIV, [], DIM_SP_DELTA, -1.0)

    # ── CALL: result = PC_index + 1 (return addr), SP_DELTA = +1 ──
    # PC_PTR holds pos_enc of current PC. We need the integer PC index.
    # We decode it from PC_PTR similar to operand decoding.
    # PC column = PROGRAM_OFFSET + pc_index, so pc_index = column - PROGRAM_OFFSET.
    # We have the pos_enc of the PC column, not the pc_index directly.
    # Use a lookup: for each possible PC position, output pc_index + 1.
    # But that's 256 hidden units. Let's use the operand instead (CALL takes an operand
    # for the jump target). The return address = current PC + 1.
    # We can compute return addr by decoding PC_PTR to an integer.
    # PC column pos_enc → integer: same as operand decode but on PC_PTR dims.
    #
    # Actually, PC_PTR encodes the COLUMN index (PROGRAM_OFFSET + pc_index).
    # To get pc_index, we decode the column index and subtract PROGRAM_OFFSET.
    # The pos_enc is +1/-1 binary of the column index.
    # pc_column_int = Σ 2^(k-1) * pe_k + (2^n-1)/2
    # pc_index = pc_column_int - PROGRAM_OFFSET
    # return_addr = pc_index + 1
    #
    # This is linear in the pe bits! So S-gating works.
    pc_ptr_weights = [(DIM_PC_PTR + k, 2.0**(k-1)) for k in range(N_POS_BITS)]
    pc_ptr_bias = sum(2.0**(k-1) for k in range(N_POS_BITS)) - PROGRAM_OFFSET + 1
    h = _gate(h, Opcode.CALL, pc_ptr_weights, DIM_RESULT, pc_ptr_bias)
    h = _gate(h, Opcode.CALL, [], DIM_SP_DELTA, 1.0)

    # ── RET: result = stack_top (return address), SP_DELTA = -1 ──
    # stack_top holds the return address. We store it in RESULT for later use
    # in the PC computation.
    h = _gate(h, Opcode.RET, [(DIM_STACK_TOP_VAL, 1.0)], DIM_RET_ADDR)
    h = _gate(h, Opcode.RET, [], DIM_SP_DELTA, -1.0)

    return W1[:h], b1[:h], W2[:, :h], b2


def make_execute_nonlinear_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 5 MLP: Compute nonlinear results (MUL, DIV, GT).

    MUL: result = (sum^2 - diff^2) / 4 where sum=a+b, diff=a-b.
         x^2 = 2 * Σ_{k=1}^{M} ReLU(x - k + 0.5) for x >= 0 (integer).
         Full: x^2 = 2 * Σ ReLU(x - k + 0.5) + 2 * Σ ReLU(-x - k + 0.5)

    GT: result = is_positive(diff) = step function at 0.5.
        Uses: ReLU(C*(x - 0.5)) - ReLU(C*(x - 0.5) - 1) for integer x.

    DIV: result = a // b. For bounded integers, use piecewise linear approx.
         a // b = floor(a/b). For integer division by specific b values,
         use: a // b = Σ_{k=1}^{max} ReLU(a - k*b + 0.5) clamped.
         This requires max/b hidden units per divisor value.
         For practical use: approximate with a lookup or iterative approach.
         SIMPLIFICATION: Use the identity floor(a/b) = (a - (a mod b)) / b.
         But mod is also nonlinear...

    For the prototype, implement MUL and GT precisely, and DIV approximately
    (correct for common small divisors via lookup).
    """
    # MUL: squaring via sum-of-ReLUs
    # For integer x in [-M, M]:
    # x^2 = 2 * Σ_{k=1}^{M} [ReLU(x - k + 0.5) + ReLU(-x - k + 0.5)]
    # Verify: x=3: 2*(ReLU(2.5)+ReLU(1.5)+ReLU(0.5) + 0+0+0) = 2*(2.5+1.5+0.5) = 9 ✓
    # Each k contributes 2 hidden units. For M=500: 1000 units per squaring.
    # Need 2 squarings (sum and diff), so 2000 units for MUL.
    # Plus GT: 2 units.
    # Plus DIV: we'll do a simple lookup for divisors 1-16, ~256 units.
    # Total: ~2300 hidden units. Large but feasible.

    M_SQ = 500  # max value for squaring (handles products up to 250*250)

    # GT: 2 units
    # MUL: 2 * 2*M_SQ = 2000 units
    # DIV: lookup for divisors 1-32, quotients 0-255: use a different approach
    #   For each possible divisor d (1..32), compute floor(a/d) via:
    #   floor(a/d) = Σ_{k=1}^{255} ReLU(a - k*d + 0.5) clamped
    #   But this is O(255*32) = 8160 units. Too many.
    #
    # SIMPLER DIV approach: for bounded a,b, use repeated subtraction logic.
    # Actually, floor(a/b) for integer a >= 0, b >= 1:
    # = number of times b fits into a
    # = Σ_{q=1}^{max_q} step(a - q*b + 0.5)
    # where step(x) = ReLU(C*x) - ReLU(C*x - 1)
    #
    # For max quotient Q=255 and max divisor D=255: need Q hidden units per (2 each).
    # But b is variable! We need the step to depend on both a AND b.
    # step(a - q*b + 0.5) involves a linear combination of a and b.
    # h_q = ReLU(a - q*b + 0.5) — this IS a linear combination (a + (-q)*b + 0.5).
    # So we can compute it directly in the MLP!
    #
    # floor(a/b) = Σ_{q=1}^{Q} [ReLU(C*(a - q*b + 0.5)) - ReLU(C*(a - q*b + 0.5) - 1)]
    # where C = 100 (scaling for clean step).
    #
    # For Q=127 (max quotient): 127 * 2 = 254 hidden units. Reasonable!
    # But we need these GATED by DIV flag. Use S-gating on top.
    #
    # Actually, the step function approach gives us floor(a/b) = count of q
    # where a >= q*b. Each step contributes 1. For Q steps: 2Q hidden units.
    #
    # Let's do Q=127 for now (handles a up to 127*255 ≈ 32000).

    Q_DIV = 127  # max quotient

    hidden_gt = 2
    hidden_mul = 2 * 2 * M_SQ  # 2 squarings
    hidden_div = 2 * Q_DIV
    hidden = hidden_gt + hidden_mul + hidden_div

    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    h = 0

    # ── GT: is_positive(diff) ──
    # GT_DIFF was computed in layer 4. Only active when GT flag is set.
    # Use S-gated step: ReLU(S*flag + C*(diff - 0.5) - S) - ReLU(S*flag + C*(diff - 0.5) - S - 1)
    C_GT = 100.0
    S_GT = 100000.0  # must be >> C_GT * max_value
    flag_gt_dim = DIM_INSTR_FLAGS + Opcode.GT.value

    W1[h, flag_gt_dim] = S_GT
    W1[h, DIM_GT_DIFF] = C_GT
    b1[h] = -C_GT * 0.5 - S_GT

    W1[h+1, flag_gt_dim] = S_GT
    W1[h+1, DIM_GT_DIFF] = C_GT
    b1[h+1] = -C_GT * 0.5 - S_GT - 1.0

    W2[DIM_RESULT, h] = 1.0
    W2[DIM_RESULT, h+1] = -1.0
    h += 2

    # ── MUL: result = (sum^2 - diff^2) / 4 ──
    S_MUL = 1000.0
    flag_mul_dim = DIM_INSTR_FLAGS + Opcode.MUL.value

    # Square of MUL_SUM → contribute to RESULT as +1/4
    for k in range(1, M_SQ + 1):
        # ReLU(S*flag + sum - k + 0.5 - S)
        W1[h, flag_mul_dim] = S_MUL
        W1[h, DIM_MUL_SUM] = 1.0
        b1[h] = -k + 0.5 - S_MUL
        W2[DIM_RESULT, h] = 2.0 / 4.0  # contribute sum^2 / 4
        h += 1

        # ReLU(S*flag - sum - k + 0.5 - S)
        W1[h, flag_mul_dim] = S_MUL
        W1[h, DIM_MUL_SUM] = -1.0
        b1[h] = -k + 0.5 - S_MUL
        W2[DIM_RESULT, h] = 2.0 / 4.0
        h += 1

    # Square of MUL_DIFF → contribute to RESULT as -1/4
    for k in range(1, M_SQ + 1):
        W1[h, flag_mul_dim] = S_MUL
        W1[h, DIM_MUL_DIFF] = 1.0
        b1[h] = -k + 0.5 - S_MUL
        W2[DIM_RESULT, h] = -2.0 / 4.0  # subtract diff^2 / 4
        h += 1

        W1[h, flag_mul_dim] = S_MUL
        W1[h, DIM_MUL_DIFF] = -1.0
        b1[h] = -k + 0.5 - S_MUL
        W2[DIM_RESULT, h] = -2.0 / 4.0
        h += 1

    # ── DIV: result = floor(a / b) ──
    # a = MUL_SUM (reused), b = MUL_DIFF (reused)
    # floor(a/b) = Σ_{q=1}^{Q} step(a - q*b)
    # step(x) = ReLU(C*x + 0.5*C) - ReLU(C*x + 0.5*C - 1) for integer x >= 0 gives 1
    # Gated by DIV flag.
    C_DIV = 100.0
    S_DIV = 100000.0
    flag_div_dim = DIM_INSTR_FLAGS + Opcode.DIV.value

    for q in range(1, Q_DIV + 1):
        # ReLU(S*flag + C*(a - q*b + 0.5) - S)
        # = ReLU(S*flag + C*a - C*q*b + 0.5*C - S)
        W1[h, flag_div_dim] = S_DIV
        W1[h, DIM_MUL_SUM] = C_DIV        # a
        W1[h, DIM_MUL_DIFF] = -C_DIV * q  # -q*b
        b1[h] = 0.5 * C_DIV - S_DIV

        W1[h+1, flag_div_dim] = S_DIV
        W1[h+1, DIM_MUL_SUM] = C_DIV
        W1[h+1, DIM_MUL_DIFF] = -C_DIV * q
        b1[h+1] = 0.5 * C_DIV - S_DIV - 1.0

        W2[DIM_RESULT, h] = 1.0
        W2[DIM_RESULT, h+1] = -1.0
        h += 2

    assert h == hidden, f"Expected {hidden}, got {h}"
    return W1, b1, W2, b2
