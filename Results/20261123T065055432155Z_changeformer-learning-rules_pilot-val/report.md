# changeformer initialization and learning-rule pilot

Started each setup from random weights and trained for 10 epoch(s) on 512 S2Looking train pairs. Scored 100 validation pairs.

Backprop uses AdamW for all parameters. Hebbian uses Oja updates on the first feature projection. Competitive uses cosine winner-take-all updates on that same projection. Both local variants use AdamW on the remaining parameters with the same supervised segmentation loss.

Each threshold maximizes binary F1 on the displayed validation subset. This is a pilot comparison on the tuning subset. The test split was unused.

| Setup | Loss | Threshold | Pixel precision | Recall | F1 | IoU | Local updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| he-backprop | 0.8107 | 0.25 | 38.35% | 33.59% | 35.82% | 21.81% | 0 |
| he-hebbian | 0.8692 | 0.20 | 36.39% | 31.10% | 33.54% | 20.15% | 2560 |
| he-competitive | 0.8081 | 0.40 | 41.85% | 31.82% | 36.15% | 22.07% | 2560 |
| xavier-backprop | 0.8148 | 0.05 | 30.84% | 31.18% | 31.01% | 18.35% | 0 |
| xavier-hebbian | 0.8361 | 0.75 | 36.98% | 32.10% | 34.37% | 20.75% | 2560 |
| xavier-competitive | 0.8098 | 0.30 | 37.25% | 31.03% | 33.86% | 20.38% | 2560 |
