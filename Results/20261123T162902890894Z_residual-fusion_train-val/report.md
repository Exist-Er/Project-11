# Frozen-model residual fusion

Trained only a 179,682-parameter residual encoder/decoder for 60 epochs on 3500 training pairs. Used 250 validation pairs for checkpoint/threshold selection and 250 separate validation pairs for scoring.

ChangeFormer and RF-DETR remained frozen. Inputs: both RGB dates, directional ChangeFormer probabilities, and max confidence-weighted RF-DETR mask probability for each date. Confidence maps retain all queries.

Evaluation uses native image grids. Thresholds are selected separately for each direction using calibration labels only. The held-out subset is held out from fusion tuning; the existing ChangeFormer checkpoints were previously selected on full validation. The test split was unused.

| Method | Precision | Recall | Binary F1 | IoU | Construction F1 | Demolition F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| changeformer_0.50 | 60.29% | 56.83% | 58.51% | 41.35% | 61.80% | 45.57% |
| changeformer_tuned | 57.74% | 58.99% | 58.35% | 41.20% | 61.65% | 45.83% |
| changeformer_matched_grid_tuned | 58.04% | 58.80% | 58.42% | 41.26% | 61.72% | 45.86% |
| fusion_0.50 | 60.94% | 59.18% | 60.05% | 42.91% | 63.61% | 46.54% |
| fusion_tuned | 59.82% | 60.15% | 59.98% | 42.84% | 63.54% | 46.69% |

## Timings and extrapolation

Run wall time: 2818.4 seconds. Frozen-output cache: 0.0 seconds for 4000 pairs. Actual devices: {'changeformer': 'cuda', 'rfdetr': 'cuda:0', 'fusion': 'cuda'}.

| Full-run plan | Frozen cache | Fusion training | Selection and scoring | Total | Planning range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,500 train + 500 val, 60_epochs | 65.4 min | 45.0 min | 1.8 min | 112.2 min | 90–168 min |
| 3,500 train + 500 val, 20_epochs | 65.4 min | 15.0 min | 0.9 min | 81.3 min | 65–122 min |

Linear extrapolation from measured pilot stage times; GPU clocks, I/O and dataset composition can vary

Existing binary footprint caches cannot replace these continuous evidence caches. Full-run estimates include fresh frozen inference. When reusing fusion caches, subtract the frozen-cache stage. Estimates assume the same input sizes, batch size and device.
