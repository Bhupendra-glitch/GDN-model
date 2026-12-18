"""Model override for the submission-owned Gated DeltaNet prefill path."""

import torch.nn.functional as F

from gdnbench.model import Qwen35


class CustomGDNPrefillModel(Qwen35):
    """Keep the reference model flow while owning the GDN prefill branch."""

    def _gdn(self, i, L, x, cache, slots, decode):
        if decode:
            return super()._gdn(i, L, x, cache, slots, decode)

        d = self.dims
        B, T, _ = x.shape
        qkv = F.linear(x, L["qkv"])
        z = F.linear(x, L["z"])
        b = F.linear(x, L["b"])
        a = F.linear(x, L["a"])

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
