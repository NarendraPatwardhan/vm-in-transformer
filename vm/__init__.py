"""Toy stack-based virtual machine with 11 instructions."""

from vm.state import VMState
from vm.program import Program, assemble
from vm.reference_interpreter import step, run
