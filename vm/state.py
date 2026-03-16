"""VM state representation."""

from dataclasses import dataclass, field


@dataclass
class VMState:
    pc: int = 0
    stack: list[int] = field(default_factory=list)
    memory: list[int] = field(default_factory=lambda: [0] * 128)
    halted: bool = False
    sp: int = -1  # stack pointer (-1 = empty)

    def push(self, val: int) -> None:
        self.sp += 1
        if self.sp < len(self.stack):
            self.stack[self.sp] = val
        else:
            self.stack.append(val)

    def pop(self) -> int:
        if self.sp < 0:
            raise RuntimeError("Stack underflow")
        val = self.stack[self.sp]
        self.sp -= 1
        return val

    def peek(self) -> int:
        if self.sp < 0:
            raise RuntimeError("Stack empty")
        return self.stack[self.sp]

    def clone(self) -> "VMState":
        return VMState(
            pc=self.pc,
            stack=self.stack[: self.sp + 1].copy(),
            memory=self.memory.copy(),
            halted=self.halted,
            sp=self.sp,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VMState):
            return NotImplemented
        return (
            self.pc == other.pc
            and self.stack[: self.sp + 1] == other.stack[: other.sp + 1]
            and self.memory == other.memory
            and self.halted == other.halted
        )
