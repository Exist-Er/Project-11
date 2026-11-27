# PhyUnfold-inspired entropy pilot

Frozen ResNet-18 on S2Looking validation. 20 pairs selected the entropy threshold and 20 disjoint pairs scored both methods. The test split was unused.

Each 4 × 4 patch in the layer1 feature difference is scored by normalized singular-value entropy. The binary score is multiplied by `1 − 0.5 × (1 − entropy)`. This tests the entropy cue alone. [PhyUnfold-Net paper](https://arxiv.org/abs/2603.19566)

The filter threshold was 0.180, giving 45.84% recall on the calibration subset against the baseline's 45.89%.

| Method | Precision | Recall | F1 | IoU | False-positive pixels per pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 (0.20) | 37.99% | 44.25% | 40.88% | 25.69% | 12,315.2 |
| ResNet-18 + entropy | 38.17% | 44.18% | 40.96% | 25.75% | 12,204.2 |

Evaluation recall gap was -0.07 percentage points. The preset tolerance was ±2 points.
**Result — fewer false-positive pixels.**

The mean normalized entropy among baseline-positive pixels was 0.761 versus 0.742 for true positives and false positives, respectively.
