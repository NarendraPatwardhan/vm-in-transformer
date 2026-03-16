"""Construct weights for execute layers.

Layer 2: READ - Attention to read stack top and second values, plus memory for LOAD.
Layer 3: EXECUTE - MLP computes results and SP/PC deltas.

This is the most complex part of the weight compiler.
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
    DIM_OPERAND_PTR,
    STACK_OFFSET, MEMORY_OFFSET, N_STACK,
    SCRATCH_OFFSET, N_SCRATCH,
)
from transformer.encoding import binary_pos_encoding


def make_read_stack_weights() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,   # head 0: read stack[SP]
    torch.Tensor, torch.Tensor, torch.Tensor,    # head 1: read stack[SP-1]
]:
    """Layer 2, Head 0: Read value at stack[SP] using SP_PTR.
    Layer 2, Head 1: Read value at stack[SP-1].

    For SP-1: We need the pos_enc of (SP_column - 1). Since SP_PTR holds the
    pos_enc of the SP column, and the SP column index = STACK_OFFSET + sp_index,
    SP-1 column = STACK_OFFSET + sp_index - 1.

    Problem: We can't subtract 1 from a binary pos_enc in an attention head.
    Solution: Use a separate approach. Instead of pointer attention, use the
    SP_FLAG directly. Stack columns have SP_FLAG=1 at the top.

    Actually, the SP value was already fetched in Layer 0 (DIM_STACK_TOP_VAL).
    We need to read SP-1. For this we use attention where:
    K reads: pos_enc of each column
    Q reads: SP_PTR (which is pos_enc of SP column)

    But we need SP-1, not SP. We need to compute SP_M1_PTR first.

    ALTERNATIVE: Use a different attention pattern for SP-1.
    The column at SP-1 is the one where:
    - It's a stack column (type[1] = 1)
    - Its index = SP_column_index - 1
    - Equivalently: it would have SP_FLAG = 1 if SP were one less

    SIMPLER: In Layer 0 we already read stack_top_val. For SP-1, we need
    the column just before the SP-flagged one. We can use a trick:

    Head 1: K reads pos_enc. Q reads SP_PTR but with bit 0 flipped.
    Flipping bit 0 of column index gives index ± 1 (for even/odd).
    This doesn't reliably give index - 1.

    PRACTICAL APPROACH: Use an additional MLP layer to compute SP_M1_PTR
    from SP_PTR. For binary pos enc: subtracting 1 in binary is the decrement
    operation. This is complex in a single MLP layer.

    SIMPLEST WORKING APPROACH: Use a lookup table in the MLP.
    For each possible SP position (0..15), hard-code the pos_enc of position-1.
    SP is stored as pos_enc in SP_PTR. We match it and output the pos_enc of SP-1.

    Actually, let me reconsider the architecture. Instead of computing SP-1
    pointer, I can use a two-head approach:

    Head 0: All columns attend to SP column → get stack top value (already done in L0)
    Head 1: Each stack column attends to the NEXT stack column (i+1).
            Then the column at SP-1 gets the value at SP (from head 0 result).
            ... this is getting convoluted.

    CLEANEST APPROACH: Add a "sp_minus_1_flag" to the state encoding.
    We set it during encoding: the column at SP-1 gets this flag = 1.
    Then attention reads from the flagged column just like SP.

    But modifying the encoding is inelegant. Let me think differently.

    FOR THE PROTOTYPE: Only instructions that need SP-1 are ADD, SUB, SWAP.
    For these, we need both stack[SP] and stack[SP-1].

    Let me use this approach:
    - Head 0 in this layer: pointer attention using SP_PTR → reads value
      into DIM_STACK_TOP_VAL (but we already have it from L0... let me
      use this for reading memory instead).

    Actually, let me restructure. Layer 0 already fetched stack_top_val.
    What we need this layer for:

    1. Read stack[SP-1] for ADD/SUB/SWAP
    2. Read memory[operand] for LOAD

    For (1), I'll compute SP_M1_PTR in a preceding MLP layer.
    For (2), I need OPERAND_PTR = pos_enc of (MEMORY_OFFSET + operand_value).

    Both require MLP computation before the attention. So let me split:
    - Layer 2: MLP to compute SP_M1_PTR and OPERAND_PTR from existing data
    - Layer 3: Attention to read using those pointers
    """
    # For now, return placeholder weights. The actual implementation
    # will be done in the weight_compiler which orchestrates the full pipeline.
    raise NotImplementedError("Use make_layer2_mlp and make_layer3_attention instead")


def make_compute_pointers_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 2 MLP: Compute derived pointers from existing state.

    Computes:
    1. SP_M1_PTR: pos_enc of column (SP_column - 1)
       SP_PTR contains pos_enc of SP column. We need pos_enc of SP_col - 1.

       For binary decrement: this requires carry propagation.
       With +1/-1 encoding, bit[k] of (n-1) depends on all bits 0..k of n.

       ReLU construction for binary decrement of +1/-1 encoded number:
       bit_k(n-1) = bit_k(n) XOR borrow_k
       borrow_0 = 1  (always subtract 1)
       borrow_{k+1} = borrow_k AND NOT bit_k(n)

       In +1/-1: NOT x = -x, AND(a,b) = ReLU(a+b-1) for 0/1 inputs.
       But these are +1/-1, not 0/1. Convert: x_01 = (x+1)/2.

       This is complex. For the prototype with max 16 stack positions
       (columns 4..19, so position values 4..19), let me use a lookup table.

       Actually there's a much simpler approach:
       pos_enc uses bits of the COLUMN INDEX. SP_PTR = pos_enc(SP_col).
       SP-1 column = SP_col - 1.
       pos_enc(n) - pos_enc(n-1) depends on n.
       But pos_enc(n-1) = pos_enc(n) XOR (a specific pattern based on trailing bits).

       For n = ...b2 b1 1: n-1 = ...b2 b1 0 → only bit 0 flips
       For n = ...b2 1 0: n-1 = ...b2 0 1 → bits 0,1 flip
       For n = ...1 0 0: n-1 = ...0 1 1 → bits 0,1,2 flip
       General: flip bits 0..k where k = position of lowest set bit.

       In +1/-1 encoding, flipping = negating.
       So pos_enc(n-1) depends on pos_enc(n) in a complex way.

       PRAGMATIC SOLUTION FOR PROTOTYPE:
       Since we only need this for stack columns (indices 4..19),
       and the stack has at most 16 elements, use a lookup approach:
       For each possible SP_PTR pattern, output the corresponding SP_M1_PTR.

       With 16 possible patterns, we need 16 hidden units, each matching
       one SP_PTR pattern via dot product, outputting the corresponding
       decremented pos_enc.

    2. OPERAND_PTR: pos_enc of column (MEMORY_OFFSET + operand_value)
       FETCHED_OPERAND contains binary +1/-1 encoding of the operand value.
       operand_value is 0..15 for memory addresses.
       Target column = MEMORY_OFFSET + operand_value.
       pos_enc(MEMORY_OFFSET + v) for v = 0..15.

       Similar lookup approach: match operand pattern, output pos_enc.
       But operand is 8 bits and we only use 0..15, so the top 4 bits
       should be -1 (zero). We match on the low 4 bits.

    For simplicity, I'll implement both as lookups.
    """
    # Number of possible SP positions: 0..15 in stack + sentinel at STACK_OFFSET-1
    n_sp_positions = N_STACK + 1  # 17 (includes sentinel for empty stack)
    # Number of possible memory addresses (0..15)
    n_mem = 16

    # Hidden units: n_sp_positions (for SP-1 lookup) + n_mem (for operand→mem ptr)
    hidden = n_sp_positions + n_mem
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    from transformer.config import DIM_SP_M1_PTR

    # SP positions to consider: sentinel (STACK_OFFSET-1) + stack columns (STACK_OFFSET..STACK_OFFSET+15)
    sp_columns = [STACK_OFFSET - 1] + [STACK_OFFSET + si for si in range(N_STACK)]

    for h_idx, sp_col in enumerate(sp_columns):
        sp_pe = binary_pos_encoding(sp_col)

        for b in range(N_POS_BITS):
            W1[h_idx, DIM_SP_PTR + b] = sp_pe[b]
        b1[h_idx] = -(N_POS_BITS - 1)  # -6

        # SP-1: clamp to sentinel column at minimum
        sp_m1_col = max(sp_col - 1, STACK_OFFSET - 1)
        sp_m1_pe = binary_pos_encoding(sp_m1_col)
        for b in range(N_POS_BITS):
            W2[DIM_SP_M1_PTR + b, h_idx] = sp_m1_pe[b]

    # ── Operand → memory pointer lookup (hidden units 16..31) ──
    # For each memory address addr (0..15):
    #   mem column = MEMORY_OFFSET + addr
    #   OPERAND encodes addr in 8-bit +1/-1 binary
    #   We match on the FETCHED_OPERAND bits

    for addr in range(n_mem):
        h = n_sp_positions + addr
        # Operand encoding for this address (8 bits, but top 4 are -1 for addr < 16)
        from vm.isa import encode_operand
        op_enc = encode_operand(addr)

        for b_idx in range(N_OPERAND_BITS):
            W1[h, DIM_FETCHED_OPERAND + b_idx] = float(op_enc[b_idx])
        # Threshold: need dot = 8 for exact match. Off-by-one gives dot = 6.
        b1[h] = -(N_OPERAND_BITS - 1)  # -7

        # Output: pos_enc of memory column
        mem_col = MEMORY_OFFSET + addr
        mem_pe = binary_pos_encoding(mem_col)
        for b in range(N_POS_BITS):
            W2[DIM_OPERAND_PTR + b, h] = mem_pe[b]

    return W1, b1, W2, b2


def make_read_values_weights() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,  # head 0: read stack[SP-1]
    torch.Tensor, torch.Tensor, torch.Tensor,  # head 1: read memory[operand]
]:
    """Layer 3 attention: Read values using computed pointers.

    Head 0: All columns attend to column pointed to by SP_M1_PTR → read its value.
            Value stored in DIM_STACK_SEC_VAL.

    Head 1: All columns attend to column pointed to by OPERAND_PTR → read its value.
            Value stored in DIM_MEM_VAL.
    """
    from transformer.config import DIM_SP_M1_PTR

    # ── Head 0: read stack[SP-1] ──
    W_K0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_K0[i, DIM_POS_ENC + i] = 1.0  # keys = pos_enc

    W_Q0 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_Q0[i, DIM_SP_M1_PTR + i] = 1.0  # queries = SP_M1_PTR

    W_V0 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V0[DIM_STACK_SEC_VAL, DIM_VALUE] = 1.0  # copy value → STACK_SEC_VAL

    # ── Head 1: read memory[operand] ──
    W_K1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_K1[i, DIM_POS_ENC + i] = 1.0

    W_Q1 = torch.zeros(HEAD_DIM, D_MODEL, dtype=torch.float64)
    for i in range(N_POS_BITS):
        W_Q1[i, DIM_OPERAND_PTR + i] = 1.0

    W_V1 = torch.zeros(D_MODEL, D_MODEL, dtype=torch.float64)
    W_V1[DIM_MEM_VAL, DIM_VALUE] = 1.0  # copy value → MEM_VAL

    return W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1


def make_execute_mlp() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Layer 4 MLP: Compute instruction results.

    Reads: DIM_INSTR_FLAGS (which instruction), DIM_STACK_TOP_VAL,
           DIM_STACK_SEC_VAL, DIM_MEM_VAL, DIM_FETCHED_OPERAND.

    Writes: DIM_RESULT (computed value), DIM_RESULT2 (for SWAP),
            DIM_ZERO_TEST (1 if TOS was zero), DIM_SP_DELTA.

    For each instruction, the "result" is:
      NOP:   no result, SP_DELTA=0
      PUSH:  result = operand_value, SP_DELTA=+1
      POP:   no result, SP_DELTA=-1
      ADD:   result = stack_sec + stack_top, SP_DELTA=-1
      SUB:   result = stack_sec - stack_top, SP_DELTA=-1
      DUP:   result = stack_top, SP_DELTA=+1
      SWAP:  result = stack_sec, result2 = stack_top, SP_DELTA=0
      LOAD:  result = mem_val, SP_DELTA=+1
      STORE: no result (write handled elsewhere), SP_DELTA=-1
      JZ:    zero_test = (stack_top == 0), SP_DELTA=-1
      HALT:  no result, SP_DELTA=0

    The operand_value needs to be decoded from +1/-1 binary to integer.

    Strategy: Use gated computation. Each instruction flag gates its result circuit.
    For integer-only values, gating is: result += flag * instruction_result.
    ReLU multiplication: flag * x = ReLU(x + flag - 1) - ReLU(-x + flag - 1)
    when flag ∈ {0, 1} and... this doesn't work cleanly.

    SIMPLER: Since only one instruction flag is 1 at a time, we can sum all
    gated results: result = Σ_i flag_i * result_i. Since flags are one-hot,
    only one term is nonzero.

    For ReLU gating of flag * x:
    flag * x = ReLU(flag + x - 1) - ReLU(flag - x - 1)  ... only for x ≥ 0
    This doesn't work for negative x.

    Better approach: Since flag is 0 or 1:
    flag * x = ReLU(x + L*flag) - ReLU(x + L*flag - L) - ReLU(x) + ReLU(x - L)
    where L is a large constant... too many units.

    CLEANEST for prototype: Use a large hidden layer where each instruction
    has dedicated hidden units that compute its result, gated by threshold:
    h = ReLU(W1 @ x + b1) where W1 checks both the flag and reads the data.

    For ADD: result = stack_sec + stack_top (when flag_ADD = 1)
      h0 = ReLU(flag_ADD + stack_sec + stack_top - 0.5)
           flag=1, s+t=val: ReLU(0.5 + val) → val+0.5 if val > -0.5
           flag=0: ReLU(-0.5 + val) → val-0.5 if val > 0.5
      h1 = ReLU(flag_ADD - stack_sec - stack_top - 0.5)
           flag=1: ReLU(0.5 - val) → 0.5-val if val < 0.5
           flag=0: ReLU(-0.5 - val) → -(0.5+val) if val < -0.5
      h0 - h1 = (flag=1): (val+0.5) - (0.5-val) = 2*val if -0.5 < val < 0.5
                           otherwise only one active...

    This is getting messy. Let me use a cleaner gating approach.

    KEY INSIGHT: For gating flag * x where flag ∈ {0,1} and x is any real:
    flag * x = ReLU(flag - 0.5) * x
    But ReLU(flag - 0.5) = 0.5 when flag=1, 0 when flag=0. So:
    2 * ReLU(flag - 0.5) * x = x when flag=1, 0 when flag=0.
    But we can't multiply in a single ReLU layer.

    NEW APPROACH: Use the one-hot property directly.
    Since exactly one flag is active, we can pre-multiply all inputs by each flag
    in the hidden layer, then extract the result.

    For instruction i with flag f_i and desired result r_i(inputs):
    If r_i is LINEAR in the inputs (ADD, SUB are linear), then:
    hidden_unit = ReLU(f_i * scale + linear_combination_of_inputs - scale + 0.5)
    When f_i = 1: ReLU(scale + linear - scale + 0.5) = ReLU(linear + 0.5)
                  = linear + 0.5 for linear > -0.5 (true for our int inputs + 0.5 margin)
    When f_i = 0: ReLU(0 + linear - scale + 0.5) = 0 (if scale large enough)

    So: hidden = ReLU(S * flag + x - S + 0.5) where S is a large scale.
    Then we subtract 0.5 in the output to get: flag * x (for |x| < S - 0.5).

    Similarly: ReLU(S * flag - x - S + 0.5) gives flag * (-x + 0.5) ≈ flag * (-x).

    Then: flag * x = ReLU(S*f + x - S + 0.5) - ReLU(S*f - x - S + 0.5) - 0.5*flag_contrib
    Hmm, need to be careful.

    Let me just use S = 1000 and:
    h_pos = ReLU(S * flag + x - S + 0.5)  → x + 0.5 when flag=1, 0 when flag=0 (for |x| < 999.5)
    h_neg = ReLU(S * flag - x - S + 0.5)  → -x + 0.5 when flag=1, 0 when flag=0

    flag * x = h_pos - h_neg (the 0.5's cancel!)

    VERIFIED:
    flag=1: h_pos = x+0.5, h_neg = -x+0.5 → x+0.5-(-x+0.5) = 2x ... no, subtraction wrong
    h_pos - h_neg = (x+0.5) - (-x+0.5) = 2x. Not x.

    Let me fix: I want flag * x, so I need (h_pos - h_neg) / 2.
    Use W2 to scale by 0.5: output += 0.5 * (h_pos - h_neg) = x when flag=1.

    YES. This works. Let me implement it.

    For each instruction, the "result" computation needs at most 2 hidden units
    (h_pos, h_neg pair) per output value.
    """
    S = 1000.0  # large scale for gating

    # Count hidden units needed:
    # NOP:   SP_DELTA=0  → 0 units (default is 0)
    # PUSH:  result=operand_val, SP_DELTA=+1 → 2 units for result, 2 for operand decode
    # POP:   SP_DELTA=-1 → 2 units
    # ADD:   result=sec+top, SP_DELTA=-1 → 2+2=4 units
    # SUB:   result=sec-top, SP_DELTA=-1 → 2+2=4 units
    # DUP:   result=top, SP_DELTA=+1 → 2+2=4 units
    # SWAP:  result=sec, result2=top, SP_DELTA=0 → 4 units
    # LOAD:  result=mem_val, SP_DELTA=+1 → 2+2=4 units
    # STORE: SP_DELTA=-1 → 2 units
    # JZ:    zero_test, SP_DELTA=-1 → 2+2+2=6 units (zero test + delta)
    # HALT:  0 units
    # Plus: operand value decode (for PUSH) needs separate handling
    #
    # But wait—operand is in +1/-1 binary. We need its integer value for PUSH.
    # operand_int = Σ_k 2^k * (bit_k + 1) / 2 = Σ_k 2^k * (bit_k/2 + 0.5)
    # This is a linear function of the bits!
    # operand_int = Σ_k 2^(k-1) * bit_k + Σ_k 2^(k-1) = Σ 2^(k-1)*bit_k + (2^n - 1)/2
    # Hmm, let me be precise.
    # bit_k ∈ {+1, -1}. actual_bit = (bit_k + 1) / 2 ∈ {0, 1}.
    # operand_int = Σ_{k=0}^{n-1} 2^k * actual_bit_k
    #             = Σ_{k=0}^{n-1} 2^k * (bit_k + 1) / 2
    #             = Σ_{k=0}^{n-1} 2^(k-1) * bit_k + Σ_{k=0}^{n-1} 2^(k-1)
    #             = Σ_{k=0}^{n-1} 2^(k-1) * bit_k + (2^n - 1) / 2
    # For n=8: operand_int = 0.5*b0 + 1*b1 + 2*b2 + ... + 64*b7 + 127.5
    #
    # This is a linear combination of the bits plus a constant.
    # So we can compute it as: W1 reads the bits with weights [0.5, 1, 2, 4, 8, 16, 32, 64]
    # and adds bias 127.5, then gates by PUSH flag.
    #
    # Actually let me verify: bit_k=+1 means actual=1, bit_k=-1 means actual=0.
    # operand value 5 = 101 binary = bits [1, 0, 1, 0, 0, 0, 0, 0]
    # encoded: [+1, -1, +1, -1, -1, -1, -1, -1]
    # 0.5*(+1) + 1*(-1) + 2*(+1) + 4*(-1) + 8*(-1) + 16*(-1) + 32*(-1) + 64*(-1) + 127.5
    # = 0.5 - 1 + 2 - 4 - 8 - 16 - 32 - 64 + 127.5 = 5. ✓

    # I'll use 2 hidden units per gated value, plus special units for operand decode.
    # Let me count: ~40 hidden units should be plenty.

    hidden = 60  # generous
    W1 = torch.zeros(hidden, D_MODEL, dtype=torch.float64)
    b1 = torch.zeros(hidden, dtype=torch.float64)
    W2 = torch.zeros(D_MODEL, hidden, dtype=torch.float64)
    b2 = torch.zeros(D_MODEL, dtype=torch.float64)

    h = 0  # current hidden unit index

    def _add_gated_value(h_idx: int, flag_opcode: Opcode, input_dims: list[tuple[int, float]],
                         output_dim: int, bias_val: float = 0.0) -> int:
        """Add a gated value: output_dim += flag * (linear_combination + bias_val).

        input_dims: list of (dim_index, weight) for the linear combination.
        Returns new h_idx after allocating hidden units.

        Uses: h_pos = ReLU(S*flag + val - S), h_neg = ReLU(S*flag - val - S)
        flag=1: h_pos - h_neg = val (for |val| < S)
        flag=0: h_pos = h_neg = 0
        """
        flag_dim = DIM_INSTR_FLAGS + flag_opcode.value

        # h_pos = ReLU(S * flag + linear_combo + bias_val - S)
        W1[h_idx, flag_dim] = S
        for dim, w in input_dims:
            W1[h_idx, dim] = w
        b1[h_idx] = bias_val - S

        # h_neg = ReLU(S * flag - linear_combo - bias_val - S)
        W1[h_idx + 1, flag_dim] = S
        for dim, w in input_dims:
            W1[h_idx + 1, dim] = -w
        b1[h_idx + 1] = -bias_val - S

        # output = h_pos - h_neg = flag * (linear_combo + bias_val)
        W2[output_dim, h_idx] = 1.0
        W2[output_dim, h_idx + 1] = -1.0

        return h_idx + 2

    # Operand bit weights for decoding to integer
    op_weights = [(DIM_FETCHED_OPERAND + k, 2.0**(k-1)) for k in range(N_OPERAND_BITS)]
    op_bias = sum(2.0**(k-1) for k in range(N_OPERAND_BITS))  # 127.5

    # ── PUSH: result = operand_int, SP_DELTA = +1 ──
    h = _add_gated_value(h, Opcode.PUSH, op_weights, DIM_RESULT, op_bias)
    h = _add_gated_value(h, Opcode.PUSH, [], DIM_SP_DELTA, 1.0)

    # ── POP: SP_DELTA = -1 ──
    h = _add_gated_value(h, Opcode.POP, [], DIM_SP_DELTA, -1.0)

    # ── ADD: result = stack_sec + stack_top, SP_DELTA = -1 ──
    h = _add_gated_value(h, Opcode.ADD,
                         [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, 1.0)],
                         DIM_RESULT)
    h = _add_gated_value(h, Opcode.ADD, [], DIM_SP_DELTA, -1.0)

    # ── SUB: result = stack_sec - stack_top, SP_DELTA = -1 ──
    h = _add_gated_value(h, Opcode.SUB,
                         [(DIM_STACK_SEC_VAL, 1.0), (DIM_STACK_TOP_VAL, -1.0)],
                         DIM_RESULT)
    h = _add_gated_value(h, Opcode.SUB, [], DIM_SP_DELTA, -1.0)

    # ── DUP: result = stack_top, SP_DELTA = +1 ──
    h = _add_gated_value(h, Opcode.DUP, [(DIM_STACK_TOP_VAL, 1.0)], DIM_RESULT)
    h = _add_gated_value(h, Opcode.DUP, [], DIM_SP_DELTA, 1.0)

    # ── SWAP: result = stack_sec (goes to SP), result2 = stack_top (goes to SP-1) ──
    h = _add_gated_value(h, Opcode.SWAP, [(DIM_STACK_SEC_VAL, 1.0)], DIM_RESULT)
    h = _add_gated_value(h, Opcode.SWAP, [(DIM_STACK_TOP_VAL, 1.0)], DIM_RESULT2)

    # ── LOAD: result = mem_val, SP_DELTA = +1 ──
    h = _add_gated_value(h, Opcode.LOAD, [(DIM_MEM_VAL, 1.0)], DIM_RESULT)
    h = _add_gated_value(h, Opcode.LOAD, [], DIM_SP_DELTA, 1.0)

    # ── STORE: SP_DELTA = -1 ──
    h = _add_gated_value(h, Opcode.STORE, [], DIM_SP_DELTA, -1.0)

    # ── JZ: zero_test = is_zero(stack_top), SP_DELTA = -1 ──
    # For zero test: use the triangular bump from arithmetic.py
    # is_zero(x) = ReLU(x+1) - 2*ReLU(x) + ReLU(x-1) for integer x
    # But we need to gate this by the JZ flag.
    # is_zero = ReLU(flag*S + x + 1 - S + 0.5) ... we'd need 3 gated terms.
    # Let me use 6 hidden units:
    # Gated x+1: h_pos = ReLU(S*f + (x+1) - S + 0.5), h_neg = ReLU(S*f - (x+1) - S + 0.5)
    #            → 0.5*(h_pos - h_neg) = f * (x+1) when f=1
    # But then I need to apply the triangular bump formula to the gated values...
    # which requires another ReLU layer. Can't do in one layer.

    # ALTERNATIVE for zero test in one layer:
    # Use the direct construction for integer inputs.
    # is_zero(x) = ReLU(x+1) - 2*ReLU(x) + ReLU(x-1)
    # Gated version: flag_JZ * is_zero(stack_top)
    #
    # We need: flag * ReLU(x+1) and flag * ReLU(x).
    # But ReLU(x+1) is not linear in x, so we can't gate it with the S trick.
    #
    # HOWEVER: for integer x, ReLU(x+1) = x+1 for x ≥ 0, 0 for x ≤ -2, and
    # for x = -1: 0. So ReLU(x+1) is piecewise linear.
    #
    # We need flag * [ReLU(x+1) - 2*ReLU(x) + ReLU(x-1)].
    # Since flag ∈ {0,1} and the expression is integer-valued ∈ {0,1}:
    #   flag * is_zero = is_zero(x) when flag=1, 0 when flag=0.
    #
    # Direct approach: use activation = ReLU(S*flag + x + 1 - S)
    #   flag=1: ReLU(x+1)
    #   flag=0: ReLU(x + 1 - S) = 0 for |x| < S-1 ✓
    #
    # So: gated_is_zero = ReLU(S*f + x + 1 - S) - 2*ReLU(S*f + x - S) + ReLU(S*f + x - 1 - S)
    # This requires 3 hidden units!

    flag_jz_dim = DIM_INSTR_FLAGS + Opcode.JZ.value

    # h_a = ReLU(S * flag_JZ + stack_top + 1 - S)
    W1[h, flag_jz_dim] = S
    W1[h, DIM_STACK_TOP_VAL] = 1.0
    b1[h] = 1.0 - S

    # h_b = ReLU(S * flag_JZ + stack_top - S)
    W1[h+1, flag_jz_dim] = S
    W1[h+1, DIM_STACK_TOP_VAL] = 1.0
    b1[h+1] = -S

    # h_c = ReLU(S * flag_JZ + stack_top - 1 - S)
    W1[h+2, flag_jz_dim] = S
    W1[h+2, DIM_STACK_TOP_VAL] = 1.0
    b1[h+2] = -1.0 - S

    # zero_test = h_a - 2*h_b + h_c
    W2[DIM_ZERO_TEST, h] = 1.0
    W2[DIM_ZERO_TEST, h+1] = -2.0
    W2[DIM_ZERO_TEST, h+2] = 1.0
    h += 3

    # JZ: SP_DELTA = -1
    h = _add_gated_value(h, Opcode.JZ, [], DIM_SP_DELTA, -1.0)

    # ── NOP: nothing to compute ──
    # ── HALT: nothing to compute (handled by checking opcode in the runner) ──

    return W1, b1, W2, b2
