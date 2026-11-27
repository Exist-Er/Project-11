# Frozen-model residual fusion pilot

Trained only a 179,682-parameter residual encoder/decoder for 20 epochs on 3500 training pairs. Used 250 validation pairs for checkpoint/threshold selection and 250 separate validation pairs for scoring.

ChangeFormer and RF-DETR remained frozen. Inputs: both RGB dates, directional ChangeFormer probabilities, and max confidence-weighted RF-DETR mask probability for each date. Confidence maps retain all queries.

Evaluation uses native image grids. Thresholds are selected separately for each direction using calibration labels only. The held-out subset is held out from fusion tuning; the existing ChangeFormer checkpoints were previously selected on full validation. The test split was unused.

| Method | Precision | Recall | Binary F1 | IoU | Construction F1 | Demolition F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| changeformer_0.50 | 60.29% | 56.83% | 58.51% | 41.35% | 61.80% | 45.57% |
| changeformer_tuned | 57.74% | 58.99% | 58.35% | 41.20% | 61.65% | 45.83% |
| changeformer_matched_grid_tuned | 58.04% | 58.80% | 58.42% | 41.26% | 61.72% | 45.86% |
| fusion_0.50 | 62.24% | 58.14% | 60.12% | 42.98% | 63.73% | 46.93% |
| fusion_tuned | 59.78% | 60.22% | 60.00% | 42.85% | 63.50% | 47.01% |

## Timings and extrapolation

Pilot wall time: 3242.5 seconds. Frozen-output cache: 3925.9 seconds for 4000 pairs. Actual devices: {'changeformer': 'cuda', 'rfdetr': 'cuda:0'}.

| Full-run plan | Frozen cache | Fusion training | Selection and scoring | Total | Planning range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,500 train + 500 val, 20_epochs | 65.4 min | 15.9 min | 1.0 min | 82.3 min | 66–123 min |

Linear extrapolation from measured pilot stage times; GPU clocks, I/O and dataset composition can vary

Existing binary footprint caches cannot replace these continuous evidence caches. Full-run estimates include fresh frozen inference. When reusing fusion caches, subtract the frozen-cache stage. Estimates assume the same input sizes, batch size and device.
