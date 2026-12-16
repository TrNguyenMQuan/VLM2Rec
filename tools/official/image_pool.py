#!/usr/bin/env python3

import argparse

IMAGE_POOLS = ("code_last", "visual_mean")
QWEN25VL_IMAGE_PAD = 151655


def last_index(last_hidden, attention_mask):
    import torch

    if attention_mask is None:
        return torch.full((last_hidden.size(0),), last_hidden.size(1) - 1, dtype=torch.long, device=last_hidden.device)
    return attention_mask.to(last_hidden.device).sum(dim=1) - 1


def visual_mean(last_hidden, input_ids, attention_mask, image_token_id):
    import torch
    import torch.nn.functional as F

    dev = last_hidden.device
    ids = input_ids.to(dev)
    attn = torch.ones_like(ids, dtype=torch.bool) if attention_mask is None else attention_mask.to(dev).bool()
    vis = (ids == image_token_id) & attn
    n = vis.sum(dim=1, keepdim=True)
    h = last_hidden.float()
    mean = (h * vis.unsqueeze(-1).float()).sum(dim=1) / n.clamp(min=1).float()
    last = h[torch.arange(h.size(0), device=dev), last_index(last_hidden, attention_mask)]
    reps = torch.where(n > 0, mean, last)
    return F.normalize(reps, dim=-1).to(last_hidden.dtype)


def image_token_id(embedder):
    cfg = getattr(embedder.model, "config", None)
    tid = getattr(cfg, "image_token_id", None) if cfg is not None else None
    return int(tid) if tid is not None else QWEN25VL_IMAGE_PAD


def pool(embedder, last_hidden, inputs, mode):
    if mode == "visual_mean" and "pixel_values" in inputs:
        return visual_mean(last_hidden, inputs["input_ids"], inputs.get("attention_mask"), image_token_id(embedder))
    return embedder._pooling(last_hidden, last_index(last_hidden, inputs.get("attention_mask")))


def make_forward(mode, light=False):
    if mode not in IMAGE_POOLS:
        raise ValueError(f"image pool {mode!r} not in {IMAGE_POOLS}")

    def forward(self, inputs):
        entry_device = next(self.model.parameters()).device
        inputs = {k: v.to(entry_device) for k, v in inputs.items() if not (light and k == "labels")}
        kwargs = {"logits_to_keep": 1} if light else {}
        outputs = self.model(**inputs, output_hidden_states=True, **kwargs)
        return pool(self, self._get_last_hidden(outputs), inputs, mode)

    return forward


def install(models_module, mode, light=False):
    models_module.VLEmbedder.forward = make_forward(mode, light)


def selftest():
    import torch
    import torch.nn.functional as F

    class Fake:
        model = None

        def _pooling(self, h, idx):
            return F.normalize(h[torch.arange(h.size(0)), idx], dim=-1)

    torch.manual_seed(0)
    pad_id, B, L, H = QWEN25VL_IMAGE_PAD, 3, 12, 6
    ids = torch.randint(10, 1000, (B, L))
    attn = torch.ones(B, L, dtype=torch.long)
    ids[0, 3:7] = pad_id
    ids[1, 2:4] = pad_id
    ids[1, 6:8] = pad_id
    attn[1, 9:] = 0
    ids[1, 9:] = pad_id
    attn[2, 8:] = 0
    h = torch.randn(B, L, H)
    fake = Fake()
    got = pool(fake, h, {"input_ids": ids, "attention_mask": attn, "pixel_values": torch.zeros(1)}, "visual_mean")
    want = torch.stack([F.normalize(h[0, 3:7].mean(0), dim=0),
                        F.normalize(torch.cat([h[1, 2:4], h[1, 6:8]]).mean(0), dim=0),
                        F.normalize(h[2, 7], dim=0)])
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
    text = pool(fake, h, {"input_ids": ids, "attention_mask": attn}, "visual_mean")
    last = torch.stack([F.normalize(h[0, 11], dim=0), F.normalize(h[1, 8], dim=0), F.normalize(h[2, 7], dim=0)])
    assert torch.allclose(text, last, atol=1e-6), "text inputs must keep last-token pooling"
    code = pool(fake, h, {"input_ids": ids, "attention_mask": attn, "pixel_values": torch.zeros(1)}, "code_last")
    assert torch.allclose(code, last, atol=1e-6), "code_last must equal the official last-token pooling"
    hb = h.to(torch.bfloat16)
    gb = pool(fake, hb, {"input_ids": ids, "attention_mask": attn, "pixel_values": torch.zeros(1)}, "visual_mean")
    assert gb.dtype == torch.bfloat16 and torch.allclose(gb.float(), want, atol=2e-2)
    print("selftest OK: visual_mean = mean of <|image_pad|> hidden states (padding ignored), text keeps last token, "
          "code_last = official pooling, dtype preserved")


def main():
    ap = argparse.ArgumentParser(description="Image-side read-out for the official VLEmbedder (text keeps last token)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()


if __name__ == "__main__":
    main()
