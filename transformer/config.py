"""Architecture constants for the transformer VM."""

import math

# Sequence layout
N_SCRATCH = 4   # scratch columns for intermediate computation
N_STACK = 16    # max stack depth
N_MEMORY = 16   # memory cells
N_PROGRAM = 32  # max program length
SEQ_LEN = N_SCRATCH + N_STACK + N_MEMORY + N_PROGRAM  # 68

# Section offsets in the sequence
SCRATCH_OFFSET = 0
STACK_OFFSET = N_SCRATCH          # 4
MEMORY_OFFSET = STACK_OFFSET + N_STACK   # 20
PROGRAM_OFFSET = MEMORY_OFFSET + N_MEMORY  # 36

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

DIM_POS_ENC = 19        # 7 dims: binary positional encoding (+1/-1)
N_POS_BITS = int(math.ceil(math.log2(SEQ_LEN)))  # 7

# ── Scratch fields (used during execution pipeline) ──
# These are written by attention/MLP layers during the fetch-decode-execute cycle.
# They live in every column's vector but are only meaningful in scratch columns.

DIM_FETCHED_OPCODE = 26    # 4 dims: opcode fetched from program
DIM_FETCHED_OPERAND = 30   # 8 dims: operand fetched from program
DIM_FETCHED_VALUE = 38     # 1 dim: value from the PC-pointed instruction col

DIM_INSTR_FLAGS = 39       # 11 dims: one-hot decoded instruction type
N_INSTR_FLAGS = 11

DIM_STACK_TOP_VAL = 50     # 1 dim: value at stack[SP]
DIM_STACK_SEC_VAL = 51     # 1 dim: value at stack[SP-1]

DIM_RESULT = 52            # 1 dim: computed result value
DIM_RESULT2 = 53           # 1 dim: second result (for SWAP)

DIM_JUMP_FLAG = 54         # 1 dim: 1.0 if should jump
DIM_ZERO_TEST = 55         # 1 dim: 1.0 if stack top was zero

DIM_SP_DELTA = 56          # 1 dim: stack pointer change (+1, 0, -1, -2)

DIM_MEM_VAL = 57           # 1 dim: value read from memory

# Pointer storage (positional encodings of target positions)
DIM_PC_PTR = 58            # 7 dims: pos_enc of PC position
DIM_SP_PTR = 65            # 7 dims: pos_enc of SP position
DIM_SP_M1_PTR = 72         # 7 dims: pos_enc of SP-1 position
DIM_OPERAND_PTR = 79       # 7 dims: pos_enc derived from operand (for LOAD/STORE/JZ)
DIM_NEW_SP_PTR = 86        # 7 dims: pos_enc of new SP position
DIM_NEW_PC_PTR = 93        # 7 dims: pos_enc of new PC position

# Total model dimension
D_MODEL = DIM_NEW_PC_PTR + N_POS_BITS  # 100
N_AUX = 0

# ── Transformer params ──
N_HEADS = 2
HEAD_DIM = N_POS_BITS      # 7: full pos encoding width for reliable addressing
N_LAYERS = 10              # fetch+decode+ptrs+read+exec+newptrs+matchcount+gatedwrite+flags+cleanup
TEMPERATURE = 50.0         # high temp drives softmax toward hardmax
