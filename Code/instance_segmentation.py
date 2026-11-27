"""RF-DETR model loading and native-grid instance inference."""


def rfdetr_instances(image, processor, model):
    import torch

    inputs = processor(images=image, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        results = processor.post_process_instance_segmentation(
            model(**inputs), threshold=0.5, target_sizes=[(image.height, image.width)]
        )[0]
    if results["segments_info"]:
        labels = results["segmentation"].cpu().numpy()
        for segment in results["segments_info"]:
            yield segment["id"], labels == segment["id"]


def load_rfdetr(checkpoint, device):
    import torch
    from transformers import AutoImageProcessor, RfDetrForInstanceSegmentation

    torch.set_num_threads(4)
    target = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    detector = RfDetrForInstanceSegmentation.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True).to(target).eval()
    return processor, detector


def rfdetr_confidence_map(image, processor, model, size):
    """Continuous building evidence: max(class confidence * mask probability).

    Retain all building queries, including those below the display threshold.
    This is a confidence feature, not a calibrated semantic probability.
    """
    import torch
    from torch.nn import functional as F

    if model.config.id2label != {0: 'building'}:
        raise ValueError('Fusion confidence maps require the pinned single-building-class RF-DETR')
    with torch.inference_mode():
        outputs = model(**processor(images=image, return_tensors='pt').to(next(model.parameters()).device))
        confidence = outputs.logits.sigmoid().amax(-1)[0]
        masks = F.interpolate(outputs.pred_masks[0, :, None].float(), size=(size, size),
                              mode='bilinear', align_corners=False)[:, 0].sigmoid()
        return (masks * confidence[:, None, None]).amax(0).cpu().numpy()
