# ChangeFormer + RF-DETR footprint baseline

Selection: **500/500 pairs** (full split). ChangeFormer input sizes: [256, 256]; RF-DETR input size: {'height': 432, 'width': 432}. RF-DETR confidence cutoff: 0.5. ChangeFormer cutoffs: [0.5, 0.5]. Metrics use the original image grid.

Scored 500 S2Looking val pairs (seed 50). All cutoffs use the same cached ChangeFormer and RF-DETR outputs. Thresholds are instance coverage percentages. Boundary F1 uses a two-pixel tolerance. False pixels added are new false-positive pixels outside the original directional change mask or binary union.

| Mask | Direction | Precision | Recall | F1 | IoU | Boundary F1 | False pixels | False pixels added |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ChangeFormer | construction | 63.32% | 60.85% | 62.06% | 44.99% | 20.76% | 1,849,927 | 0 |
| ChangeFormer | demolition | 56.13% | 39.38% | 46.29% | 30.11% | 14.39% | 636,725 | 0 |
| ChangeFormer | binary_union | 62.49% | 56.45% | 59.32% | 42.16% | 19.43% | 2,415,485 | 0 |
| 70% whole instances | construction | 79.61% | 24.07% | 36.97% | 22.68% | 17.11% | 323,551 | 67,053 |
| 70% whole instances | demolition | 75.62% | 19.94% | 31.56% | 18.73% | 13.23% | 132,965 | 18,012 |
| 70% whole instances | binary_union | 78.73% | 23.53% | 36.24% | 22.13% | 16.34% | 453,248 | 84,422 |
| 50% whole instances | construction | 75.93% | 32.18% | 45.20% | 29.20% | 19.03% | 535,239 | 199,899 |
| 50% whole instances | demolition | 72.35% | 23.34% | 35.29% | 21.42% | 15.36% | 184,518 | 44,024 |
| 50% whole instances | binary_union | 75.29% | 30.52% | 43.43% | 27.74% | 18.30% | 714,139 | 236,274 |
| 40% whole instances | construction | 72.00% | 34.58% | 46.72% | 30.48% | 19.60% | 705,550 | 331,602 |
| 40% whole instances | demolition | 70.05% | 23.46% | 35.15% | 21.32% | 15.41% | 207,482 | 56,656 |
| 40% whole instances | binary_union | 71.79% | 32.34% | 44.59% | 28.69% | 18.73% | 905,947 | 378,047 |
