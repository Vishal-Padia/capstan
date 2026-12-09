from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformerBlock


def _swap(fn):
    original = QwenImageTransformerBlock._modulate
    QwenImageTransformerBlock._modulate = fn

    def undo():
        QwenImageTransformerBlock._modulate = original

    return undo


# Same math as diffusers' _modulate for the modulate_index=None case Qwen-Image text-to-image uses: must pass.
def same():
    def modulate(self, x, mod_params, index=None):
        assert index is None
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)

    return _swap(modulate)


# What a naive fused kernel does: keeps the intermediate in fp32 and rounds once. Must fail.
def fp32_modulate():
    def modulate(self, x, mod_params, index=None):
        shift, scale, gate = mod_params.chunk(3, dim=-1)
        out = x.float() * (1 + scale.unsqueeze(1).float()) + shift.unsqueeze(1).float()
        return out.to(x.dtype), gate.unsqueeze(1)

    return _swap(modulate)
