"""Patch-entropy weighting for the frozen directional ResNet-18."""

import numpy as np
import torch

from baseline import resize_logits


FEATURE_STAGE = "ResNet-18 layer1"
PATCH = 4
PENALTY = 0.5


def patch_entropy(delta):
    """Return normalized singular-value entropy per spatial feature patch."""
    channels, height, width = delta.shape
    if height % PATCH or width % PATCH:
        raise ValueError("Feature grid must be divisible by the entropy patch size")
    patches = delta.unfold(1, PATCH, PATCH).unfold(2, PATCH, PATCH)
    matrices = patches.permute(1, 2, 0, 3, 4).reshape(-1, channels, PATCH * PATCH)
    # Small CPU matrices avoid CUDA SVD workspace requirements.
    singular = torch.linalg.svdvals(matrices.float().cpu())
    mass = singular.sum(dim=-1, keepdim=True)
    spectrum = singular / mass.clamp_min(torch.finfo(singular.dtype).tiny)
    entropy = -torch.special.xlogy(spectrum, spectrum).sum(dim=-1) / np.log(singular.shape[-1])
    return entropy.reshape(1, 1, height // PATCH, width // PATCH).clamp_(0, 1)


@torch.inference_mode()
def directional_scores(predictor, before, after):
    features = []
    handle = predictor.model.stages[0].register_forward_hook(
        lambda _module, _inputs, output: features.append(output)
    )
    try:
        logits = predictor.scores(before, after)
    finally:
        handle.remove()
    shape = (after.height, after.width)
    probabilities = resize_logits(logits, shape).sigmoid()[0].cpu().numpy()
    earlier, later = features[0]
    entropy = resize_logits(patch_entropy(later - earlier), shape)[0, 0].numpy()
    return probabilities, entropy


def entropy_weighted(scores, entropy):
    return scores * (1 - PENALTY * (1 - entropy))


class EntropyResNetMasks:
    def __init__(self, predictor, threshold):
        self.predictor = predictor
        self.threshold = threshold

    def predict_masks(self, before, after):
        scores, entropy = directional_scores(self.predictor, before, after)
        return entropy_weighted(scores, entropy) >= self.threshold
