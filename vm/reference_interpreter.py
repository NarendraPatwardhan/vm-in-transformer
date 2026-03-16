"""Reference interpreter for the stack-based VM."""

from vm.isa import Opcode
from vm.state import VMState
from vm.program import Program


def step(state: VMState, program: Program) -> VMState:
    """Execute one instruction, returning new state."""
    s = state.clone()

    if s.halted or s.pc >= len(program):
        s.halted = True
        return s

    instr = program[s.pc]

    match instr.opcode:
        # Control flow
        case Opcode.NOP:
            s.pc += 1

        case Opcode.HALT:
            s.halted = True

        case Opcode.JZ:
            val = s.pop()
            if val == 0:
                s.pc = instr.operand
            else:
                s.pc += 1

        case Opcode.CALL:
            s.push(s.pc + 1)
            s.pc = instr.operand

        case Opcode.RET:
            addr = s.pop()
            s.pc = addr

        # Stack manipulation
        case Opcode.PUSH:
            s.push(instr.operand)
            s.pc += 1

        case Opcode.POP:
            s.pop()
            s.pc += 1

        case Opcode.DUP:
            val = s.peek()
            s.push(val)
            s.pc += 1

        case Opcode.SWAP:
            b = s.pop()
            a = s.pop()
            s.push(b)
            s.push(a)
            s.pc += 1

        # Memory access
        case Opcode.LOAD:
            s.push(s.memory[instr.operand])
            s.pc += 1

        case Opcode.STORE:
            val = s.pop()
            s.memory[instr.operand] = val
            s.pc += 1

        # Arithmetic & comparison
        case Opcode.ADD:
            b = s.pop()
            a = s.pop()
            s.push(a + b)
            s.pc += 1

        case Opcode.SUB:
            b = s.pop()
            a = s.pop()
            s.push(a - b)
            s.pc += 1

        case Opcode.MUL:
            b = s.pop()
            a = s.pop()
            s.push(a * b)
            s.pc += 1

        case Opcode.DIV:
            b = s.pop()
            a = s.pop()
            s.push(a // b if b != 0 else 0)
            s.pc += 1

        case Opcode.GT:
            b = s.pop()
            a = s.pop()
            s.push(1 if a > b else 0)
            s.pc += 1

    return s


def run(program: Program, max_steps: int = 1000) -> list[VMState]:
    """Run program, returning trace of states (initial + each step)."""
    state = VMState()
    trace = [state.clone()]

    for _ in range(max_steps):
        if state.halted:
            break
        state = step(state, program)
        trace.append(state.clone())

    return trace
