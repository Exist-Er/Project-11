"""Load a local baseline checkpoint and predict on the original image grid."""

import numpy as np
import torch

from baseline import MODEL_VERSION, DirectionalResNet, decode_masks, image_tensor


class Predictor:
    def __init__(self, checkpoint_path, device="auto", threads=4):
        torch.set_num_threads(threads)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python session")
        self.device = torch.device(device)
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        self.config = checkpoint["config"]
        if self.config.get("model_version") != MODEL_VERSION:
            raise ValueError("Checkpoint model version does not match the directional ResNet")
        self.model = DirectionalResNet()
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, before, after):
        if before.size != after.size:
            raise ValueError("Before and after images must share a pixel grid")
        size = self.config["size"]
        return self.model(
            image_tensor(before.convert("RGB"), size).unsqueeze(0).to(self.device),
            image_tensor(after.convert("RGB"), size).unsqueeze(0).to(self.device),
        )

    @torch.inference_mode()
    def predict(self, before, after, threshold=None):
        if threshold is None:
            threshold = self.config["threshold"]
        directions, binary = decode_masks(
            self.scores(before, after), (after.height, after.width), threshold
        )
        return directions[0].cpu().numpy(), binary[0].cpu().numpy()


def save_masks(directory, sample_id, directions, binary):
    from PIL import Image

    for folder, mask in zip(("new", "demolition", "binary"), (*directions, binary)):
        target = directory / folder
        target.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).save(target / f"{sample_id}.png")
