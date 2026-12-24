"""The backbone interface: a complete Qwen3.5-0.8B implementation, as used by the end-to-end evaluation.

A backbone is any class with this interface:

    class Backbone:
        def __init__(self, weights: dict, dims): ...
            # weights: {name: bf16 CUDA tensor} from gdnbench.weights.load_weights (your own copy: re-layout as you like)
            # dims:    gdnbench.config.Dims (layer types, sizes)
        def prefill(self, input_ids, max_len) -> logits:
            # input_ids: [B, T] int64 on the GPU (all sequences in a batch have the same length T)
            # starts a NEW batch (forget any previous one); max_len = T + the number of decode steps that will follow
            # returns the next-token logits for the last position: [B, vocab], any float dtype
        def decode(self, input_ids) -> logits:
            # input_ids: [B] int64, one new token per sequence of the current batch; returns [B, vocab] logits

The evaluation calls prefill once per batch and then decode up to (max_len - T) times. A submission's solution.py
may define a class named `Backbone`; if it doesn't, the end-to-end evaluation uses SlotBackbone below, i.e. the
organizers' pipeline with the submission's kernels in the five slots.
"""
import torch

from .model import Qwen35


class SlotBackbone:
    """The organizers' pipeline (gdnbench/model.py) behind the backbone interface, with the given slot kernels.
    With the baseline slots this is the base model (correctness) and the baseline backbone (speed)."""

    def __init__(self, weights: dict, dims, slots):
        self.model = Qwen35(weights, dims)
        self.slots = slots
        self.cache = None

    def prefill(self, input_ids, max_len):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            shape = getattr(input_ids, "shape", type(input_ids))
            raise ValueError(f"input_ids must have shape [B, T], got {shape}")
        if input_ids.dtype != torch.int64:
            raise TypeError(f"input_ids must use torch.int64, got {input_ids.dtype}")
        if input_ids.device != self.model.device:
            raise ValueError(
                f"input_ids are on {input_ids.device}, but model weights are on {self.model.device}"
            )
        if input_ids.shape[0] <= 0 or input_ids.shape[1] <= 0:
            raise ValueError("prefill batch and prompt length must be positive")
        if not isinstance(max_len, int) or max_len < input_ids.shape[1]:
            raise ValueError(
                f"max_len must be an integer at least as large as prompt length ({input_ids.shape[1]})"
            )
        self.cache = None                           # free the previous batch's cache before allocating a new one
        self.cache = self.model.new_cache(input_ids.shape[0], max_len)
        return self.model.forward(input_ids, self.cache, self.slots)[:, -1]

    def decode(self, input_ids):
        if self.cache is None:
            raise RuntimeError("decode() called before prefill(); no active cache exists")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 1:
            shape = getattr(input_ids, "shape", type(input_ids))
            raise ValueError(f"decode input_ids must have shape [B], got {shape}")
        if input_ids.shape[0] != self.cache.batch:
            raise ValueError(
                f"decode batch is {input_ids.shape[0]}, but active cache batch is {self.cache.batch}"
            )
        return self.model.forward(input_ids[:, None], self.cache, self.slots)[:, -1]
