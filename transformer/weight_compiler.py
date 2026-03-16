"""Weight compiler: assembles all layer weights into a TransformerVM.

The transformer forward pass (9 layers) computes a full instruction cycle:
  Layer 0: Fetch — attention reads PC-flagged and SP-flagged columns
  Layer 1: Decode — MLP maps opcode to instruction flags
  Layer 2: Compute pointers — MLP derives SP-1 and memory pointers
  Layer 3: Read values — attention reads stack[SP-1] and memory[operand]
  Layer 4: Execute — MLP computes results, SP delta, zero test
  Layer 5: Compute new pointers — MLP derives NEW_SP_PTR and NEW_PC_PTR
  Layer 6: Write values — MLP writes RESULT to target stack/memory column
  Layer 7: Write flags — MLP updates SP_FLAG and PC_FLAG
  Layer 8: Cleanup — MLP zeros all scratch dimensions for next cycle
"""

from transformer.attention import HullKVAttention, MultiHeadAttention
from transformer.mlp import CompiledMLP
from transformer.layer import TransformerLayer
from transformer.config import D_MODEL, TEMPERATURE

from compiler.fetch_weights import make_fetch_weights
from compiler.decode_weights import make_decode_weights
from compiler.execute_weights import (
    make_compute_pointers_mlp,
    make_read_values_weights,
    make_execute_mlp,
)
from compiler.writeback_weights import make_compute_new_pointers_mlp
from compiler.write_value_weights import make_match_count_mlp, make_gated_write_mlp
from compiler.write_flags_weights import make_write_flags_mlp
from compiler.cleanup_weights import make_cleanup_mlp


def compile_layers() -> list[TransformerLayer]:
    """Compile all transformer layers with hardcoded weights."""

    layers = []

    # ── Layer 0: Fetch (attention only) ──
    W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1 = make_fetch_weights()
    head0 = HullKVAttention(W_K0, W_Q0, W_V0, temperature=TEMPERATURE)
    head1 = HullKVAttention(W_K1, W_Q1, W_V1, temperature=TEMPERATURE)
    fetch_attn = MultiHeadAttention([head0, head1])
    layers.append(TransformerLayer(attention=fetch_attn))

    # ── Layer 1: Decode (MLP only) ──
    W1, b1, W2, b2 = make_decode_weights()
    decode_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=decode_mlp))

    # ── Layer 2: Compute pointers (MLP only) ──
    W1, b1, W2, b2 = make_compute_pointers_mlp()
    pointers_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=pointers_mlp))

    # ── Layer 3: Read values (attention only) ──
    W_K0, W_Q0, W_V0, W_K1, W_Q1, W_V1 = make_read_values_weights()
    head0 = HullKVAttention(W_K0, W_Q0, W_V0, temperature=TEMPERATURE)
    head1 = HullKVAttention(W_K1, W_Q1, W_V1, temperature=TEMPERATURE)
    read_attn = MultiHeadAttention([head0, head1])
    layers.append(TransformerLayer(attention=read_attn))

    # ── Layer 4: Execute (MLP only) ──
    W1, b1, W2, b2 = make_execute_mlp()
    exec_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=exec_mlp))

    # ── Layer 5: Compute new pointers (MLP only) ──
    W1, b1, W2, b2 = make_compute_new_pointers_mlp()
    new_ptrs_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=new_ptrs_mlp))

    # ── Layer 6: Compute match counts (MLP only) ──
    W1, b1, W2, b2 = make_match_count_mlp()
    match_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=match_mlp))

    # ── Layer 7: Gated value writes (MLP only) ──
    W1, b1, W2, b2 = make_gated_write_mlp()
    gated_write_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=gated_write_mlp))

    # ── Layer 8: Write flags (MLP only) ──
    W1, b1, W2, b2 = make_write_flags_mlp()
    write_flags_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=write_flags_mlp))

    # ── Layer 9: Cleanup (MLP only) ──
    W1, b1, W2, b2 = make_cleanup_mlp()
    cleanup_mlp = CompiledMLP(W1, b1, W2, b2)
    layers.append(TransformerLayer(mlp=cleanup_mlp))

    return layers
