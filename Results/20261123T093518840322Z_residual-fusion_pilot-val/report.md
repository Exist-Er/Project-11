# Frozen-model residual fusion pilot

Trained only a 179,682-parameter residual encoder/decoder for 10 epochs on 128 training pairs. Used 20 validation pairs for checkpoint/threshold selection and 20 separate validation pairs for scoring.

ChangeFormer and RF-DETR remained frozen. Inputs: both RGB dates, directional ChangeFormer probabilities, and max confidence-weighted RF-DETR mask probability for each date. Confidence maps retain all queries.

Evaluation uses native image grids. Thresholds are selected separately for each direction using calibration labels only. The held-out subset is held out from fusion tuning; the existing ChangeFormer checkpoints were previously selected on full validation. The test split was unused.

| Method | Precision | Recall | Binary F1 | IoU | Construction F1 | Demolition F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| changeformer_0.50 | 68.73% | 52.67% | 59.64% | 42.49% | 59.44% | 54.29% |
| changeformer_tuned | 64.15% | 53.01% | 58.05% | 40.89% | 58.79% | 51.46% |
| changeformer_matched_grid_tuned | 64.56% | 52.73% | 58.05% | 40.90% | 58.77% | 51.53% |
| fusion_0.50 | 66.93% | 55.69% | 60.80% | 43.67% | 61.14% | 53.75% |
| fusion_tuned | 63.25% | 54.50% | 58.55% | 41.39% | 59.96% | 50.68% |

## Timings and extrapolation

Pilot wall time: 189.7 seconds. Frozen-output cache: 169.2 seconds for 168 pairs. Actual devices: {'changeformer': 'cuda', 'rfdetr': 'cuda:0'}.

| Full-run plan | Frozen cache | Fusion training | Selection and scoring | Total | Planning range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,500 train + 500 val, 10_epochs | 67.2 min | 7.7 min | 0.6 min | 75.5 min | 60–113 min |
| 3,500 train + 500 val, 20_epochs | 67.2 min | 15.5 min | 0.9 min | 83.5 min | 67–125 min |

Linear extrapolation from measured pilot stage times; GPU clocks, I/O and dataset composition can vary

Existing binary footprint caches cannot replace these continuous evidence caches. Full-run estimates include fresh frozen inference. When reusing fusion caches, subtract the frozen-cache stage. Estimates assume the same input sizes, batch size and device.
