# Frozen-model residual fusion pilot

Trained only a 179,682-parameter residual encoder/decoder for 2 epochs on 4 training pairs. Used 2 validation pairs for checkpoint/threshold selection and 2 separate validation pairs for scoring.

ChangeFormer and RF-DETR remained frozen. Inputs: both RGB dates, directional ChangeFormer probabilities, and max confidence-weighted RF-DETR mask probability for each date. Confidence maps retain all queries.

Evaluation uses native image grids. Thresholds are selected separately for each direction using calibration labels only. The held-out subset is held out from fusion tuning; the existing ChangeFormer checkpoints were previously selected on full validation. The test split was unused.

| Method | Precision | Recall | Binary F1 | IoU | Construction F1 | Demolition F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| changeformer_0.50 | 70.81% | 80.53% | 75.36% | 60.46% | 80.57% | 0.00% |
| changeformer_tuned | 75.19% | 78.35% | 76.74% | 62.26% | 82.31% | 0.00% |
| changeformer_matched_grid_tuned | 71.44% | 80.37% | 75.64% | 60.82% | 80.90% | 0.00% |
| fusion_0.50 | 71.46% | 80.37% | 75.65% | 60.84% | 80.91% | 0.00% |
| fusion_tuned | 71.46% | 80.37% | 75.65% | 60.84% | 80.91% | 0.00% |

## Timings and extrapolation

Pilot wall time: 13.7 seconds. Frozen-output cache: 13.2 seconds for 8 pairs. Actual devices: {'changeformer': 'cuda', 'rfdetr': 'cuda:0'}.

| Full-run plan | Frozen cache | Fusion training | Selection and scoring | Total | Planning range |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,500 train + 500 val, 2_epochs | 110.0 min | 3.5 min | 0.5 min | 113.9 min | 91–171 min |
| 3,500 train + 500 val, 20_epochs | 110.0 min | 35.1 min | 1.0 min | 146.0 min | 117–219 min |

Linear extrapolation from measured pilot stage times; GPU clocks, I/O and dataset composition can vary

Existing binary footprint caches cannot replace these continuous evidence caches. Full-run estimates include fresh frozen inference. When reusing fusion caches, subtract the frozen-cache stage. Estimates assume the same input sizes, batch size and device.
