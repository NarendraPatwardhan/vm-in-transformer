"""TransformerVM: executes programs by looping compiled transformer layers.

Each iteration: one forward pass through 10 compiled layers = one instruction.
No Python logic in the execution loop — all computation is in the weights.
"""

import torch
from vm.isa import Opcode, decode_opcode
from vm.state import VMState
from vm.program import Program
from transformer.encoding import encode_state, decode_state
from transformer.weight_compiler import compile_layers
from transformer.config import (
    DIM_OPCODE, DIM_PC_FLAG, DIM_FETCHED_OPCODE, N_OPCODE_BITS,
    PROGRAM_OFFSET, N_PROGRAM, COL_WORK,
)


class TransformerVM:
    """Executes programs using compiled transformer layers.

    The entire instruction cycle (fetch, decode, execute, write-back, cleanup)
    is implemented in 10 transformer layers with hardcoded weights.
    The only Python in the loop is reading the opcode to check for HALT.
    """

    def __init__(self):
        self.layers = compile_layers()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Run one forward pass through all compiled layers = one instruction."""
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def run(self, program: Program, max_steps: int = 1000) -> list[VMState]:
        """Run a program, returning trace of VM states."""
        state = VMState()
        X = encode_state(state, program)
        trace = [state.clone()]

        for _ in range(max_steps):
            if state.halted:
                break

            # Read opcode at PC to detect HALT before executing
            pc_col = -1
            for i in range(N_PROGRAM):
                if X[DIM_PC_FLAG, PROGRAM_OFFSET + i].item() > 0.5:
                    pc_col = PROGRAM_OFFSET + i
                    break
            if pc_col >= 0:
                opcode_bits = X[DIM_OPCODE:DIM_OPCODE + N_OPCODE_BITS, pc_col].tolist()
                if decode_opcode(opcode_bits) == Opcode.HALT:
                    state = state.clone()
                    state.halted = True
                    trace.append(state)
                    break

            X = self.forward(X)
            state = decode_state(X, len(program))
            trace.append(state.clone())

        return trace
