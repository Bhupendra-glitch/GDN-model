"""Custom model execution using the submission's Gated DeltaNet kernels."""

import torch
import torch.nn.functional as F

from gdnbench.model import Qwen35, rmsnorm_zc


class CustomGDNModel(Qwen35):
    """Keep reference layer math while reusing hidden storage for residuals."""

    @torch.no_grad()
    def forward(self, ids, cache, slots, all_logits=False):
        d = self.dims
        B, T = ids.shape
        pos0 = cache.length
        decode = pos0 > 0
        assert not decode or T == 1, "decode steps take exactly one token per sequence"
        assert pos0 + T <= cache.max_len

        h = F.embedding(ids, self.embed)
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)

        for i, L in enumerate(self.layers):
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                x = self._gdn(i, L, x, cache, slots, decode)
            else:
                x = self._attn(i, L, x, cache, cos, sin, pos0, decode)
            h.add_(x)

            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            x = F.linear(F.silu(F.linear(x, L["gate"])) * F.linear(x, L["up"]), L["down"])
            h.add_(x)

        h = rmsnorm_zc(h, self.final_norm, d.eps)
        if not all_logits:
            h = h[:, -1:]
        cache.length += T
        return F.linear(h, self.embed)

    def _gdn(self, i, L, x, cache, slots, decode):
        d = self.dims
        B, T, _ = x.shape
        qkv = F.linear(x, L["qkv"])
        z = F.linear(x, L["z"])
        b = F.linear(x, L["b"])
        a = F.linear(x, L["a"])

        if decode:
            q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
            o = slots.gdn_decode(
                q1.contiguous(),
                a[:, 0].contiguous(),
                b[:, 0].contiguous(),
                L["A_log"],
                L["dt_bias"],
                cache.ssm[i],
            )
        else:
            qkv, cache.conv[i] = slots.conv1d_prefill(qkv, L["conv_w"])
            o, cache.ssm[i] = slots.gdn_prefill(
                qkv.contiguous(), a, b, L["A_log"], L["dt_bias"]
            )

        y = slots.gated_rmsnorm(
            o.reshape(-1, d.lin_dv).contiguous(),
            z.reshape(-1, d.lin_dv),
            L["norm_w"],
            d.eps,
        )
        return F.linear(y.reshape(B, T, -1), L["out"])
