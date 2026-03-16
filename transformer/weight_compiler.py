"""Weight compiler: assembles all layer weights into a TransformerVM.

The transformer forward pass (12 layers) computes a full instruction cycle:
  Layer 0:  Fetch — attention reads PC-flagged and SP-flagged columns
  Layer 1:  Decode — MLP maps opcode to instruction flags
  Layer 2:  Compute pointers — MLP derives SP-1 and memory pointers
  Layer 3:  Read values — attention reads stack[SP-1] and memory[operand]
  Layer 4:  Execute (linear) — MLP computes ADD/SUB/PUSH/etc + MUL/DIV intermediates
  Layer 5:  Execute (nonlinear) — MLP computes MUL (squaring), DIV, GT
  Layer 6:  Compute new pointers — MLP derives NEW_SP_PTR and NEW_PC_PTR
  Layer 7:  Match counts — MLP computes per-bit position matches
  Layer 8:  Gated writes — MLP writes RESULT to target stack/memory column
  Layer 9:  Write flags — MLP updates SP_FLAG and PC_FLAG
  Layer 10: Cleanup (pass 1) — MLP zeros scratch dimensions
  Layer 11: Cleanup (pass 2) — MLP zeros any residual from nonlinear layer
"""

from transformer.attention import HullKVAttention, MultiHeadAttention
from transformer.mlp import CompiledMLP
from transformer.layer import TransformerLayer
from transformer.config import D_MODEL, TEMPERATURE

from layers.fetch import make_fetch_weights
from layers.decode import make_decode_weights
from layers.execute import (
    make_compute_pointers_mlp,
    make_read_values_weights,
    make_execute_mlp,
    make_execute_nonlinear_mlp,
)
from layers.pointers import make_compute_new_pointers_mlp
from layers.write_values import make_match_count_mlp, make_gated_write_mlp
from layers.write_flags import make_write_flags_mlp
from layers.cleanup import make_cleanup_mlp


def compile_layers() -> list[TransformerLayer]:
    """Compile all transformer layers with hardcoded weights."""
    layers = []

    # Layer 0: Fetch (attention)
    W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1 = make_fetch_weights()
    head0 = HullKVAttention(W_K0, W_Q0, W_V0, temperature=TEMPERATURE)
    head1 = HullKVAttention(W_K1, W_Q1, W_V1, temperature=TEMPERATURE)
    layers.append(TransformerLayer(attention=MultiHeadAttention([head0, head1])))

    # Layer 1: Decode (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_decode_weights())))

    # Layer 2: Compute pointers (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_compute_pointers_mlp())))

    # Layer 3: Read values (attention)
    W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1 = make_read_values_weights()
    head0 = HullKVAttention(W_K0, W_Q0, W_V0, temperature=TEMPERATURE)
    head1 = HullKVAttention(W_K1, W_Q1, W_V1, temperature=TEMPERATURE)
    layers.append(TransformerLayer(attention=MultiHeadAttention([head0, head1])))

    # Layer 4: Execute linear (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_execute_mlp())))

    # Layer 5: Execute nonlinear (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_execute_nonlinear_mlp())))

    # Layer 6: Compute new pointers (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_compute_new_pointers_mlp())))

    # Layer 7: Match counts (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_match_count_mlp())))

    # Layer 8: Gated value writes (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_gated_write_mlp())))

    # Layer 9: Write flags (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_write_flags_mlp())))

    # Layer 10: Cleanup pass 1 (MLP)
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_cleanup_mlp())))

    # Layer 11: Cleanup pass 2 (MLP) — handles residuals from nonlinear layer
    layers.append(TransformerLayer(mlp=CompiledMLP(*make_cleanup_mlp())))

    return layers
