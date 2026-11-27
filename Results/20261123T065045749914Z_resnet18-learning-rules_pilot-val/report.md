# resnet18 initialization and learning-rule pilot

Started each setup from random weights and trained for 10 epoch(s) on 512 S2Looking train pairs. Scored 100 validation pairs.

Backprop uses AdamW for all parameters. Hebbian uses Oja updates on the first feature projection. Competitive uses cosine winner-take-all updates on that same projection. Both local variants use AdamW on the remaining parameters with the same supervised segmentation loss.

Each threshold maximizes binary F1 on the displayed validation subset. This is a pilot comparison on the tuning subset. The test split was unused.

| Setup | Loss | Threshold | Pixel precision | Recall | F1 | IoU | Local updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| he-backprop | 0.7297 | 0.60 | 37.04% | 36.43% | 36.74% | 22.50% | 0 |
| he-hebbian | 0.7327 | 0.35 | 35.37% | 32.50% | 33.88% | 20.39% | 2560 |
| he-competitive | 0.7323 | 0.20 | 37.69% | 34.44% | 35.99% | 21.94% | 2560 |
| xavier-backprop | 0.7563 | 0.30 | 41.04% | 35.25% | 37.92% | 23.40% | 0 |
| xavier-hebbian | 0.7754 | 0.05 | 73.45% | 1.96% | 3.81% | 1.94% | 2560 |
| xavier-competitive | 0.7414 | 0.15 | 34.40% | 33.90% | 34.15% | 20.59% | 2560 |
