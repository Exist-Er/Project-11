# ChangeFormer + RF-DETR footprint baseline

Scored 20 S2Looking val pairs (seed 50). All cutoffs use the same cached ChangeFormer and RF-DETR outputs. Thresholds are instance coverage percentages. Boundary F1 uses a two-pixel tolerance. False pixels added are new false-positive pixels outside the original directional change mask or binary union.

| Mask | Direction | Precision | Recall | F1 | IoU | Boundary F1 | False pixels | False pixels added |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ChangeFormer | construction | 67.15% | 63.76% | 65.41% | 48.60% | 21.52% | 47,235 | 0 |
| ChangeFormer | demolition | 40.13% | 28.75% | 33.50% | 20.12% | 10.63% | 15,038 | 0 |
| ChangeFormer | binary_union | 64.68% | 57.81% | 61.05% | 43.94% | 19.66% | 57,333 | 0 |
| 40% whole instances | construction | 76.35% | 22.34% | 34.56% | 20.89% | 11.48% | 10,481 | 6,457 |
| 40% whole instances | demolition | 13.37% | 1.70% | 3.02% | 1.53% | 2.67% | 3,869 | 987 |
| 40% whole instances | binary_union | 70.58% | 18.96% | 29.89% | 17.57% | 10.07% | 14,350 | 7,444 |
