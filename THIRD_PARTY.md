# Third-party sources, licenses and attribution

This project uses external scientific methods, software, datasets and pretrained models. Their respective terms apply separately. The project owner has not yet selected a license for their original contributions. MIT is a reasonable permissive choice for original code if the owner wants to allow reuse, modification and redistribution. Apache-2.0 is another option with express patent terms. Choose and add the corresponding LICENSE only after confirming ownership and any course/institution restrictions.

## Software and model assets

| Component | Source | License or redistribution status |
| --- | --- | --- |
| ChangeFormer (original code) | [wgcban/ChangeFormer](https://github.com/wgcban/ChangeFormer) | MIT |
| Open-CD | [likyoo/open-cd](https://github.com/likyoo/open-cd) | Apache-2.0 |
| Published S2Looking ChangeFormer checkpoint and its resolved config | [SvenLigensa/building-change-detection](https://github.com/SvenLigensa/building-change-detection/blob/main/models/model_checkpoints.txt) | No explicit redistribution license was located on the benchmark repository. Excluded from the public snapshot. Obtain from the publisher and confirm terms before redistributing the original or fine-tuned weights. |
| AnyChange / torchange | [Z-Zheng/pytorch-change-models](https://github.com/Z-Zheng/pytorch-change-models) | Apache-2.0 |
| Segment Anything (SAM) | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | Apache-2.0 |
| RF-DETR | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | Apache-2.0 for the model family used here |
| RF-DETR satellite buildings checkpoint | [merve/rf-detr-seg-satellite-buildings](https://huggingface.co/merve/rf-detr-seg-satellite-buildings) | Model card declares Apache-2.0 |
| PyTorch and torchvision | [PyTorch](https://github.com/pytorch/pytorch), [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause |
| S2Looking and LEVIR-CD+ | [Official dataset repository](https://github.com/S2Looking/Dataset) | Download links are provided, but an explicit dataset redistribution license was not located. Request confirmation from the dataset maintainers for redistribution. The paper's CC BY license does not establish a license for all underlying imagery. |

Install dependencies from their upstream sources. When redistributing third-party licensed code or assets, include the required copyright notices, license texts, and applicable NOTICE files. The private checkpoint backup includes selected local weights and third-party dependencies under Git-ignored directories. The public Git repository excludes these assets, satellite imagery, copied paper figures, course handouts and presentation exports. A citation alone does not grant redistribution rights.

## Research citations

- Shen, L., Lu, Y., Chen, H., Wei, H., Xie, D., Yue, J., Chen, R., Lv, S., and Jiang, B. (2021). *S2Looking: A Satellite Side-Looking Dataset for Building Change Detection*. Remote Sensing, 13(24), 5094. https://doi.org/10.3390/rs13245094
- He, K., Zhang, X., Ren, S., and Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. https://arxiv.org/abs/1512.03385
- Bandara, W. G. C., and Patel, V. M. (2022). *A Transformer-Based Siamese Network for Change Detection*. IGARSS. https://arxiv.org/abs/2201.01293
- Li, K., et al. (2024, revised 2025). *Open-CD: A Comprehensive Toolbox for Change Detection*. https://arxiv.org/abs/2407.15317
- Ligensa, S. *Building Change Detection* (checkpoint repository). https://github.com/SvenLigensa/building-change-detection
- Kirillov, A., et al. (2023). *Segment Anything*. ICCV. https://arxiv.org/abs/2304.02643
- Zheng, Z., Zhong, Y., Zhang, L., and Ermon, S. (2024). *Segment Any Change*. NeurIPS. https://arxiv.org/abs/2402.01188
- Lei, Z., Ren, Y., and Chang, J. (2026). *PhyUnfold-Net: Advancing Remote Sensing Change Detection with Physics-Guided Deep Unfolding*. Preprint. https://arxiv.org/abs/2603.19566
- Robinson, I., Robicheaux, P., Popov, M., Ramanan, D., and Peri, N. (2026). *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*. ICLR. https://proceedings.iclr.cc/paper_files/paper/2026/hash/5bed8703db85ab27dc32f6a42f8fbdb6-Abstract-Conference.html
- Merve. *rf-detr-seg-satellite-buildings*. Hugging Face model card. https://huggingface.co/merve/rf-detr-seg-satellite-buildings

The project's entropy experiments are inspired by PhyUnfold-Net's singular-value entropy prior. Its residual fusion network, directional adaptation, footprint voting, evaluation and reviewer integration are project contributions. AI coding assistance was used during development and is documented in the implementation notes. Broader literature studied during the project is documented in the local literature notes.
