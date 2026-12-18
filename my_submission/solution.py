"""Submission template. Copy this directory, then replace the bodies below with your own kernels.

Rules of the interface (full contracts in GDN_Kernel_Challenge.pdf, section 3):
  * keep these exact function names and signatures;
  * keep all five functions: the evaluator requires every one of them. Optimize any of them in place; a function you
    leave as the baseline call is still evaluated, but shows no improvement;
  * every input tensor is a contiguous CUDA tensor; don't modify inputs except the state marked "in place";
  * launch your work on torch.cuda.current_stream().

As given, every function just calls the baseline, so `python evaluate.py submission_template` reports ~1.0x.
"""
import torch

from gdnbench import reference          # the baseline (= the reference); handy while you build your own kernels
from kernels.gated_rmsnorm import gated_rmsnorm as _gated_rmsnorm_triton
from kernels.conv1d_decode import conv1d_decode as _conv1d_decode_triton
from kernels.conv1d_prefill import conv1d_prefill as _conv1d_prefill_triton
from kernels.gdn_decode import gdn_decode as _gdn_decode_triton
from kernels.gdn_prefill import gdn_prefill as _gdn_prefill_triton


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    return _conv1d_prefill_triton(x, weight)


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    return _conv1d_decode_triton(x, conv_state, weight)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return _gdn_prefill_triton(qkv, a, b, A_log, dt_bias)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    return _gdn_decode_triton(qkv, a, b, A_log, dt_bias, state)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    return _gated_rmsnorm_triton(x, z, weight, eps)


# ---------------------------------------------------------------------------------------------------------------
# Part 2 (optional): your own backbone for the end-to-end evaluation (contract: GDN_Kernel_Challenge.pdf, section 4).
# Without a class named `Backbone`, the end-to-end part runs the organizers' pipeline with the five kernels above.
# This version is exactly that, written out, so you can see the interface; replace it with your optimized model.
from gdnbench.backbone import SlotBackbone                                     # noqa: E402
from gdnbench.slots import Slots                                               # noqa: E402
from custom_gdn_prefill import CustomGDNPrefillModel                           # noqa: E402


def _submission_slots():
    return Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)


class SlotBackboneFallback(SlotBackbone):
    """Original reference-model orchestration with the submission's kernel slots."""

    def __init__(self, weights, dims):
        super().__init__(weights, dims, _submission_slots())


class Backbone(SlotBackbone):
    """Reference model flow with a submission-owned GDN prefill override."""

    def __init__(self, weights, dims):
        self.model = CustomGDNPrefillModel(weights, dims)
        self.slots = _submission_slots()
        self.cache = None
