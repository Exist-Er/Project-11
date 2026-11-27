# ChangeFormer + RF-DETR footprint baseline

Scored 20 S2Looking val pairs (seed 50). All cutoffs use the same cached ChangeFormer and RF-DETR outputs. Thresholds are instance coverage percentages. Boundary F1 uses a two-pixel tolerance. False pixels added are new false-positive pixels outside the original directional change mask or binary union.

| Mask | Direction | Precision | Recall | F1 | IoU | Boundary F1 | False pixels | False pixels added |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ChangeFormer | construction | 67.15% | 63.76% | 65.41% | 48.60% | 21.52% | 47,235 | 0 |
| ChangeFormer | demolition | 40.13% | 28.75% | 33.50% | 20.12% | 10.63% | 15,038 | 0 |
| ChangeFormer | binary_union | 64.68% | 57.81% | 61.05% | 43.94% | 19.66% | 57,333 | 0 |
| 70% whole instances | construction | 88.74% | 13.40% | 23.28% | 13.17% | 7.44% | 2,574 | 860 |
| 70% whole instances | demolition | 18.89% | 1.70% | 3.12% | 1.59% | 2.74% | 2,564 | 238 |
| 70% whole instances | binary_union | 80.26% | 11.50% | 20.12% | 11.19% | 6.71% | 5,138 | 1,098 |
| 50% whole instances | construction | 86.28% | 17.98% | 29.76% | 17.48% | 9.85% | 4,331 | 1,984 |
| 50% whole instances | demolition | 18.89% | 1.70% | 3.12% | 1.59% | 2.74% | 2,564 | 238 |
| 50% whole instances | binary_union | 80.15% | 15.33% | 25.73% | 14.77% | 8.74% | 6,895 | 2,222 |
| 40% whole instances | construction | 76.35% | 22.34% | 34.56% | 20.89% | 11.48% | 10,481 | 6,457 |
| 40% whole instances | demolition | 13.37% | 1.70% | 3.02% | 1.53% | 2.67% | 3,869 | 987 |
| 40% whole instances | binary_union | 70.58% | 18.96% | 29.89% | 17.57% | 10.07% | 14,350 | 7,444 |
