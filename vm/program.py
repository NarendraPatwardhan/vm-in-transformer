"""Program representation and assembler."""

from vm.isa import Instruction, Opcode, HAS_OPERAND


class Program:
    def __init__(self, instructions: list[Instruction]):
        self.instructions = instructions

    def __len__(self) -> int:
        return len(self.instructions)

    def __getitem__(self, idx: int) -> Instruction:
        return self.instructions[idx]


def assemble(text: str) -> Program:
    """Parse assembly text into a Program.

    Example:
        assemble("PUSH 5\\nDUP\\nPUSH 1\\nSUB\\nHALT")
    """
    instructions = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        mnemonic = parts[0].upper()
        opcode = Opcode[mnemonic]
        operand = int(parts[1]) if len(parts) > 1 else 0
        instructions.append(Instruction(opcode, operand))
    return Program(instructions)
