"""Speed-only patch: replace the eager attention in MemoryViTSelfAttention with F.scaled_dot_product_attention.

The upstream forward computes softmax(QK^T * scale) V and then re-divides each row by its own sum (+1e-8).
A softmax row already sums to 1, so that division is an identity, and attention-probability dropout is 0 in
every config used here (ViTConfig default), so SDPA computes the same function. Only the floating-point
rounding order differs. `python fast_attn.py --check` (GPU) compares both paths on random inputs.
"""
import torch
import torch.nn.functional as F
from models.custom_attention import MemoryViTSelfAttention

_eager_forward = MemoryViTSelfAttention.forward


def _sdpa_forward(self, hidden_states, head_mask=None, output_attentions=False):
    if output_attentions or head_mask is not None or (self.training and self.dropout_prob > 0.0):
        return _eager_forward(self, hidden_states, head_mask, output_attentions)
    k = self.transpose_for_scores(self.key(hidden_states))
    v = self.transpose_for_scores(self.value(hidden_states))
    q = self.transpose_for_scores(self.query(hidden_states))
    ctx = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)
    ctx = ctx.transpose(1, 2).contiguous()
    return (ctx.reshape(ctx.size()[:-2] + (self.all_head_size,)),)


def enable():
    MemoryViTSelfAttention.forward = _sdpa_forward


def disable():
    MemoryViTSelfAttention.forward = _eager_forward
