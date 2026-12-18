"""Load the existing Wan text encoder without initializing discarded full weights."""

import torch

from fmd_avatar.paths import MODELS_ROOT
from fmd_avatar.vendor.wan.t5 import umt5_xxl
from fmd_avatar.vendor.wan.tokenizers import HuggingfaceTokenizer


class TextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        base = MODELS_ROOT / "Wan2.2-TI2V-5B"
        self.text_encoder = umt5_xxl(
            encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device="meta"
        )
        weights = torch.load(
            base / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True, mmap=False
        )
        self.text_encoder.load_state_dict(weights, strict=True, assign=True)
        self.text_encoder.eval().requires_grad_(False)
        self.tokenizer = HuggingfaceTokenizer(
            name=str(base / "google/umt5-xxl"), seq_len=512, clean="whitespace"
        )

    @property
    def device(self):
        return next(self.text_encoder.parameters()).device

    def forward(self, text_prompts: list[str]) -> dict:
        ids, mask = self.tokenizer(text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)
        for u, v in zip(context, seq_lens):
            u[v:] = 0.0
        return {"prompt_embeds": context}
