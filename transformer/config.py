"""Architecture constants for the transformer VM."""

import math

# Sequence layout
N_SCRATCH = 4       # scratch columns for intermediate computation
N_STACK = 64        # max stack depth
N_MEMORY = 128      # memory cells
N_PROGRAM = 256     # max program length
SEQ_LEN = N_SCRATCH + N_STACK + N_MEMORY + N_PROGRAM  # 452

# Section offsets in the sequence
SCRATCH_OFFSET = 0
STACK_OFFSET = N_SCRATCH                   # 4
MEMORY_OFFSET = STACK_OFFSET + N_STACK     # 68
PROGRAM_OFFSET = MEMORY_OFFSET + N_MEMORY  # 196

# We designate specific scratch columns for specific roles:
COL_WORK = SCRATCH_OFFSET + 0    # main work column (fetched instr, computation)
COL_SP_COPY = SCRATCH_OFFSET + 1 # copy of stack pointer info
COL_EXTRA = SCRATCH_OFFSET + 2   # extra scratch
COL_EXTRA2 = SCRATCH_OFFSET + 3  # extra scratch

# ── Column vector layout ──
# Each column is a D_MODEL-dimensional vector with these fields:

DIM_VALUE = 0           # 1 dim: data payload (integer value)

DIM_TYPE = 1            # 4 dims: one-hot type tag
N_TYPE = 4              # [scratch, stack, memory, instruction]

DIM_OPCODE = 5          # 4 dims: binary +1/-1 encoded opcode
N_OPCODE_BITS = 4

DIM_OPERAND = 9         # 8 dims: binary +1/-1 encoded operand
N_OPERAND_BITS = 8

DIM_SP_FLAG = 17        # 1 dim: 1.0 at current stack top position

DIM_PC_FLAG = 18        # 1 dim: 1.0 at current program counter position

DIM_POS_ENC = 19        # N_POS_BITS dims: binary positional encoding (+1/-1)
N_POS_BITS = int(math.ceil(math.log2(SEQ_LEN)))  # 9 (for 452 positions)

# ── Scratch fields (used during execution pipeline) ──

DIM_FETCHED_OPCODE = DIM_POS_ENC + N_POS_BITS          # 4 dims
DIM_FETCHED_OPERAND = DIM_FETCHED_OPCODE + N_OPCODE_BITS  # 8 dims
DIM_FETCHED_VALUE = DIM_FETCHED_OPERAND + N_OPERAND_BITS   # 1 dim

DIM_INSTR_FLAGS = DIM_FETCHED_VALUE + 1                 # 16 dims (one per opcode)
N_INSTR_FLAGS = 16  # 0x00..0x0F

DIM_STACK_TOP_VAL = DIM_INSTR_FLAGS + N_INSTR_FLAGS     # 1 dim
DIM_STACK_SEC_VAL = DIM_STACK_TOP_VAL + 1               # 1 dim

DIM_RESULT = DIM_STACK_SEC_VAL + 1                      # 1 dim
DIM_RESULT2 = DIM_RESULT + 1                            # 1 dim (for SWAP)

DIM_JUMP_FLAG = DIM_RESULT2 + 1                         # 1 dim
DIM_ZERO_TEST = DIM_JUMP_FLAG + 1                       # 1 dim

DIM_SP_DELTA = DIM_ZERO_TEST + 1                        # 1 dim
DIM_MEM_VAL = DIM_SP_DELTA + 1                          # 1 dim

# MUL/DIV intermediates (computed in layer 4a, used in layer 4b)
DIM_MUL_SUM = DIM_MEM_VAL + 1                          # 1 dim: a + b
DIM_MUL_DIFF = DIM_MUL_SUM + 1                         # 1 dim: a - b
DIM_GT_DIFF = DIM_MUL_DIFF + 1                         # 1 dim: a - b for GT

# CALL/RET: return address stored as PC+1 value
DIM_RET_ADDR = DIM_GT_DIFF + 1                         # 1 dim: return address (PC index)

# Pointer storage (positional encodings of target positions)
DIM_PC_PTR = DIM_RET_ADDR + 1                          # N_POS_BITS dims
DIM_SP_PTR = DIM_PC_PTR + N_POS_BITS                    # N_POS_BITS dims
DIM_SP_M1_PTR = DIM_SP_PTR + N_POS_BITS                # N_POS_BITS dims
DIM_OPERAND_PTR = DIM_SP_M1_PTR + N_POS_BITS           # N_POS_BITS dims
DIM_NEW_SP_PTR = DIM_OPERAND_PTR + N_POS_BITS          # N_POS_BITS dims
DIM_NEW_PC_PTR = DIM_NEW_SP_PTR + N_POS_BITS           # N_POS_BITS dims

# Total model dimension
D_MODEL = DIM_NEW_PC_PTR + N_POS_BITS
N_AUX = 0

# ── Transformer params ──
N_HEADS = 2
HEAD_DIM = N_POS_BITS      # full pos encoding width for reliable addressing
N_LAYERS = 12              # fetch+decode+ptrs+read+exec_linear+exec_nonlinear+newptrs+matchcount+gatedwrite+flags+cleanup+cleanup2
TEMPERATURE = 50.0         # high temp drives softmax toward hardmax
