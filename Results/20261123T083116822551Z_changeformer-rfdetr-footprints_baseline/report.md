# ChangeFormer + RF-DETR footprint baseline

Scored 8 S2Looking test pairs (seed 50). All cutoffs use the same cached ChangeFormer and RF-DETR outputs. Thresholds are instance coverage percentages. Boundary F1 uses a two-pixel tolerance. False pixels added are new false-positive pixels outside the original directional change mask or binary union.

| Mask | Direction | Precision | Recall | F1 | IoU | Boundary F1 | False pixels | False pixels added |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ChangeFormer | construction | 69.56% | 42.41% | 52.69% | 35.77% | 19.76% | 12,704 | 0 |
| ChangeFormer | demolition | 65.32% | 50.04% | 56.67% | 39.53% | 21.70% | 10,755 | 0 |
| ChangeFormer | binary_union | 68.57% | 45.95% | 55.03% | 37.96% | 20.82% | 22,847 | 0 |
| 70% whole instances | construction | 91.22% | 32.07% | 47.46% | 31.11% | 23.36% | 2,114 | 398 |
| 70% whole instances | demolition | 72.67% | 16.58% | 26.99% | 15.60% | 20.41% | 2,524 | 169 |
| 70% whole instances | binary_union | 86.08% | 26.42% | 40.43% | 25.34% | 22.75% | 4,636 | 567 |
| 50% whole instances | construction | 90.94% | 32.81% | 48.22% | 31.77% | 24.98% | 2,239 | 438 |
| 50% whole instances | demolition | 74.66% | 41.77% | 53.57% | 36.58% | 24.46% | 5,737 | 3,062 |
| 50% whole instances | binary_union | 86.59% | 37.79% | 52.62% | 35.70% | 25.63% | 6,348 | 1,817 |
| 40% whole instances | construction | 90.94% | 32.81% | 48.22% | 31.77% | 24.98% | 2,239 | 438 |
| 40% whole instances | demolition | 74.66% | 41.77% | 53.57% | 36.58% | 24.46% | 5,737 | 3,062 |
| 40% whole instances | binary_union | 86.59% | 37.79% | 52.62% | 35.70% | 25.63% | 6,348 | 1,817 |
