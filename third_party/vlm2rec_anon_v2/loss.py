"""The two sequence-to-item objectives used to train VLM2Rec."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cosine_scores(sequences, targets):
    """Pairwise cosine scores; compute the small score matrix in float32."""
    sequences = F.normalize(sequences.float(), dim=-1)
    targets = F.normalize(targets.float(), dim=-1)
    return sequences @ targets.T


class WPCL(nn.Module):
    """User-wise weak-modality penalty on in-batch target negatives."""

    def __init__(self, args):
        super().__init__()
        if args.temp_cf <= 0:
            raise ValueError("temp_cf must be positive")
        self.temperature = args.temp_cf
        # The paper learns positive alpha and beta via softplus reparameterization.
        self.raw_alpha = nn.Parameter(torch.tensor(math.log(math.expm1(0.5))))
        self.raw_beta = nn.Parameter(torch.tensor(math.log(math.expm1(0.8))))

    @property
    def alpha(self):
        return F.softplus(self.raw_alpha)

    @property
    def beta(self):
        return F.softplus(self.raw_beta)

    def forward(self, fused_seq_repr, fused_target_repr, item_repr):
        text_seq, text_target, image_seq, image_target = item_repr
        batch_size = fused_seq_repr.size(0)
        if batch_size < 2:
            raise ValueError("WPCL needs at least two sequence-target pairs per batch")

        text_scores = _cosine_scores(text_seq, text_target)
        image_scores = _cosine_scores(image_seq, image_target)
        negatives = ~torch.eye(batch_size, dtype=torch.bool, device=text_scores.device)

        def margin(scores):
            positive = scores.diagonal()
            negative_mean = scores.masked_fill(~negatives, 0).sum(dim=1) / (batch_size - 1)
            return positive - negative_mean

        text_margin = margin(text_scores)
        image_margin = margin(image_scores)
        strong_margin = torch.maximum(text_margin, image_margin)
        weak_margin = torch.minimum(text_margin, image_margin)
        gap = strong_margin.detach() - weak_margin
        penalty = 1 + self.beta * F.softplus(self.alpha * gap)

        # Each user's single penalty multiplies *all* of that user's negatives.
        fused_scores = _cosine_scores(fused_seq_repr, fused_target_repr) / self.temperature
        logits = fused_scores + negatives * penalty.log().unsqueeze(1)
        labels = torch.arange(batch_size, device=fused_scores.device)
        return F.cross_entropy(logits, labels)


class CRTR(nn.Module):
    """Symmetric KL over the same ordered in-batch targets in both modalities."""

    def __init__(self, args):
        super().__init__()
        if args.temp_aux <= 0:
            raise ValueError("temp_aux must be positive")
        self.temperature = args.temp_aux

    def forward(self, item_repr):
        text_seq, text_target, image_seq, image_target = item_repr
        text_scores = _cosine_scores(text_seq, text_target) / self.temperature
        image_scores = _cosine_scores(image_seq, image_target) / self.temperature
        log_text = F.log_softmax(text_scores, dim=-1)
        log_image = F.log_softmax(image_scores, dim=-1)
        text_prob = log_text.exp()
        image_prob = log_image.exp()
        kl_text_image = (text_prob * (log_text - log_image)).sum(dim=-1)
        kl_image_text = (image_prob * (log_image - log_text)).sum(dim=-1)
        return 0.5 * (kl_text_image + kl_image_text).mean()
