# Project 50 · Building change review

**Status:** Academic project completed (November 2026). Development on hiatus.

Repository: [Exist-Er/Project-11](https://github.com/Exist-Er/Project-11). Original project code is released under the [MIT license](LICENSE).

A research prototype for identifying new construction and demolition from satellite imagery and screening potential encroachment against a reviewer-supplied permitted area.

See [reproduction and dependency notes](Docs/Reproducing.md), [citations and third-party terms](THIRD_PARTY.md), and [project citation metadata](CITATION.cff).


The local web app reviews construction and demolition in co-registered before and after imagery. Use **Reviewer** to select a model and screen predicted construction against a polygon. Use **Experiments** to inspect saved evaluations, training curves, and the AnyChange validation pilot.

## Launch

This repository contains recorded results under `Results/`. The private local backup also includes the selected fusion checkpoint, its two directional ChangeFormer checkpoints, and RF-DETR assets under ignored `Runs/` and `Models/` directories. Those model assets are excluded from normal Git commits. After moving or extracting the backup, run `python Code/restore_checkpoints.py` to verify hashes and restore local paths. See the [reproduction guide](Docs/Reproducing.md) for data and environment setup.

From the project root, start the app and open [the Reviewer](http://127.0.0.1:8765).

```fish
.venv/bin/python Code/main.py reviewer
```

Choose a model and run in the browser. Use a saved S2Looking validation pair or upload two co-registered images on the same pixel grid. The Reviewer also accepts optional construction and demolition annotation masks.

| Environment | Purpose |
| --- | --- |
| `.venv` | Reviewer, ResNet-18 training and evaluation |
| `.venv-opencd` | Open-CD and ChangeFormer training and inference. The Reviewer calls this environment for ChangeFormer. |
| `.venv-anychange` | SAM and AnyChange proposal generation for the validation pilot |

See the [implementation guide](Docs/Implementation.md) for training, evaluation, and launch options, and the [AnyChange pilot guide](Docs/AnyChange-Pilot.md) for the pilot setup.

## Final recorded results

| Model | Evaluation split | Binary change F1 | Construction F1 | Demolition F1 |
| --- | --- | ---: | ---: | ---: |
| ResNet-18 (trained from scratch) | Test, 1,000 pairs | 41.40% | 44.12% | 30.22% |
| Published ChangeFormer MiT-B0 | Test, 1,000 pairs | 64.77% | — | — |
| Directional ChangeFormer (fine-tuned) | Test, 1,000 pairs | — | 57.73% | 41.50% |
| Directional ChangeFormer, threshold 0.50 | Fusion evaluation subset, 250 validation pairs | 58.51% | 61.80% | 45.57% |
| **Residual fusion, threshold 0.50, 20 epochs (retained checkpoint)** | Same 250 validation pairs | **60.12%** | 63.73% | 46.93% |
| Residual fusion, threshold 0.50, 60 epochs | Same 250 validation pairs | 60.05% | 63.61% | 46.54% |

The retained fusion checkpoint is the 20-epoch full-data run. Fusion remains an experiment; the Reviewer uses the retained directional ChangeFormer checkpoints. The fusion holdout is separate from fusion tuning but the upstream ChangeFormer checkpoints were selected on the full validation split. The fusion test split was unused. Published weights and training-from-scratch results have different training histories. The app supports human review of potential construction outside a supplied boundary.

## Model choices and saved results

The [Reviewer model manifest](Code/reviewer_models.json) pins the training runs and validation calibration available in the model selector. ResNet-18 uses the saved validation calibration. ChangeFormer uses the pinned construction and demolition checkpoints with their two-class argmax operating point (0.50). A new training or evaluation run appears in Experiments without changing the pinned Reviewer selection. Pass `--checkpoint` and `--calibration` to preselect a ResNet-18 run explicitly.

- [ResNet-18 test benchmark](Results/20261122T111319686308Z_resnet18_evaluate-test/summary.json)
- [Published binary ChangeFormer test benchmark](Results/20261122T212557178204Z_changeformer-mit-b0_evaluate-test/summary.json)
- Directional ChangeFormer test results for [construction](Results/20261122T220719710538Z_changeformer-mit-b0-construction_evaluate-test/summary.json) and [demolition](Results/20261122T223115687322Z_changeformer-mit-b0-demolition_evaluate-test/summary.json)
- [AnyChange validation report](Results/20261122T235925867236Z_changeformer-anychange_validation-pilot/report.md)

## Whole-building instance masks

Choose **ChangeFormer + instance footprints**. The Reviewer segments each date independently, then marks the whole instance when the selected percentage of its pixel mask intersects the corresponding ChangeFormer mask. Choose **70%, 50%, 40%, or 30%** in **Minimum building overlap**; 70% remains the default. Changing this option re-analyzes the loaded pair. It checks after-image instances for construction and before-image instances for demolition. The original ChangeFormer mask supplies polygon screening.

For building-specific instance segmentation, install Transformers and download the [satellite building RF-DETR weights](https://huggingface.co/merve/rf-detr-seg-satellite-buildings) from the project root.

```fish
.venv/bin/python -m pip install 'transformers>=5.9,<6'
and .venv/bin/hf download merve/rf-detr-seg-satellite-buildings \
    config.json preprocessor_config.json model.safetensors \
    --revision 05b80dce9a57701724ad6a0fc052827c8b724257 \
    --local-dir Models/BuildingInstances
```

RF-DETR runs in the Reviewer’s `.venv`. Automatic SAM object candidates are available through `.venv-anychange` when RF-DETR is unavailable. When uploading a pair, you can supply aligned grayscale building ID PNGs with zero for background and a distinct integer ID per building. A supplied ID map takes precedence for that date.

## PhyUnfold-inspired entropy pilot

Choose **ResNet-18 + entropy baseline** in the Reviewer to apply entropy weighting to the baseline's construction and demolition scores. The model uses the same frozen checkpoint and the threshold pinned from the entropy pilot. The pilot measured the union of the two directional masks.

Run `.venv/bin/python Code/main.py entropy-pilot` to repeat the comparison. By default, 20 S2Looking validation pairs select the filter threshold and 20 separate pairs measure performance. Find the comparison in the run report through **Experiments**.

## Initialization and learning-rule pilots

Run from the project root to try all six combinations of He or Xavier initialization with backprop, Hebbian, or competitive learning.

```fish
.venv/bin/python Code/learning_rule_pilot.py --model resnet18
.venv-opencd/bin/python Code/learning_rule_pilot.py --model changeformer
```

Each setup starts from random weights. The local-learning variants apply Oja or cosine winner-take-all updates to one existing feature projection. The rest of the model uses supervised AdamW. ResNet-18 trains on directional labels and ChangeFormer trains on the binary change label. Both score binary masks on the same native validation grids. Set `--initialization xavier --rule hebbian` to run a single setup.

`Code/` contains the app and experiment commands. `Data/` holds S2Looking, `Models/` holds published weights and configs, `Runs/` holds checkpoints and results, and `Docs/` holds implementation notes and references.

## Code organization and footprint evaluation

`run_utils.py` owns project paths and atomic run-file writes. `directional.py`
provides the prediction adapters; its ChangeFormer session keeps both checkpoints
loaded in one Open-CD worker for a sequence of pairs. `instance_segmentation.py`
handles RF-DETR inference, while `footprint_voting.py` contains the model-independent
overlap rules. `metrics.py` contains shared scoring helpers.

The Reviewer service remains in `reviewer.py`. Model discovery lives in
`model_registry.py`, uploads and overlays in `reviewer_images.py`, footprint
orchestration in `footprint_service.py`, saved experiment access in
`experiment_store.py`, and HTTP routes in `reviewer_http.py`.

Evaluate all 500 validation pairs with existing checkpoints, without training:

```bash
.venv/bin/python -u Code/main.py footprint-baseline --split val --pairs 500 --device cuda
```

The original `Code/footprint_baseline.py` command remains supported. The default
sample count remains 20; use `--pairs 500` explicitly for the full validation split.
Each pair runs both directional ChangeFormer models and RF-DETR on both dates.
The default coverage cutoffs (70%, 50%, 40%) share those outputs. Add `--coverage 50 40 30` to include the 30% cutoff in a new evaluation. Existing caches without 30% masks cannot be rescored at 30% without fresh inference. Predictions are
scored against labels on the original image grid.

Each new run records selection size, input sizes, thresholds, requested device,
actual devices, processed/total counts, and stage timings. `progress.json` and
`summary.json` update after each completed pair. Timings describe the current
invocation and exclude the original cost of reused cached predictions.

Resume an interrupted run using the exact saved image selection and model hashes:

```bash
.venv/bin/python -u Code/main.py footprint-baseline --resume Runs/YOUR_RUN_DIRECTORY --device cuda
```

Resume reuses complete pair caches and recomputes missing or incomplete entries.
It also accepts older footprint runs with their original configuration format.
Use `--from-run Runs/YOUR_RUN_DIRECTORY` to score completed caches without inference.
The run must not be active in another process when resuming or rescoring it.
Already-running commands continue with the code they loaded; restart with
`--resume` to use the persistent worker after stopping the old command.

Run the focused regression checks with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

For the inference-only smoke suite across all three environments and all 16
Reviewer model/run choices, run this from a terminal that can open a localhost port:

```bash
.venv/bin/python -u tests/smoke_all.py
```

This suite uses CPU, existing checkpoints, and a reduced AnyChange point grid. It
checks training entry points with `--help` and does not run optimizer steps. Phase
logs and a combined `summary.json` are saved in a new `Runs/*_smoke-all_validation`
directory.

## Frozen-model residual fusion

`fusion_model.py` defines a 179,682-parameter residual encoder/decoder. Its ten
input channels are before/after RGB (six), ChangeFormer directional probabilities
(two), and RF-DETR building-confidence maps for before/after (two). Each RF-DETR
confidence map takes the maximum of query class confidence multiplied by mask
probability, retaining all queries rather than discarding those below 0.50.
These are confidence features, not calibrated semantic probabilities.

The model predicts bounded corrections to the ChangeFormer logits. Its correction
head starts at zero, preserving the ChangeFormer input at initialization. Only the
fusion network trains; both upstream models stay frozen in separate inference
runtimes. Existing binary footprint caches do not contain the continuous evidence
needed here, so the pilot writes a new cache under its own run directory.

Run a timed GPU pilot:

```bash
.venv/bin/python -u Code/train_fusion.py --device cuda \
  --train-pairs 128 --calibration-pairs 20 --evaluation-pairs 20 --epochs 10
```

The calibration and evaluation validation subsets are disjoint. The best epoch
is selected on calibration F1 at the 256-pixel fusion grid. Directional thresholds
are then selected using native-grid calibration labels. The separate evaluation
subset compares raw ChangeFormer, threshold-tuned ChangeFormer, a baseline matched
to the fusion input grid, and fusion. The existing ChangeFormer checkpoints were
previously selected on full validation, so this is a fusion pilot rather than an
independent final benchmark. Test labels are unused.

Each run saves `best.pth`, input/provenance metadata, caches, epoch history, per-pair
scores, `report.md`, and a timing extrapolation in `summary.json`. No new fusion
checkpoint is automatically selected by the Reviewer.

For a full run using all 3,500 training pairs and all 500 validation pairs split
between calibration and fusion evaluation:

```bash
.venv/bin/python -u Code/train_fusion.py --device cuda \
  --train-pairs 3500 --calibration-pairs 250 --evaluation-pairs 250 --epochs 20
```

The timing estimate includes fresh frozen inference, fusion training, epoch
selection and native-grid scoring. Its planning range is an extrapolation, not
a measured full-run duration. The optional final 1,000-pair test cost is reported
separately; the pilot does not execute that final test.

To train another fusion variant on the same selected pairs without repeating
upstream inference, use the completed fusion run as a cache source:

```bash
.venv/bin/python -u Code/train_fusion.py --device cuda \
  --from-cache Runs/YOUR_FUSION_RUN --epochs 20
```

This creates a separate checkpoint and report. Dataset selection, fusion size,
and random seed are inherited from the source, and upstream model hashes must
match. This does not expand a pilot cache to the full dataset.

New full-split runs use the `_residual-fusion_train-val` suffix. Subset runs
use `_residual-fusion_pilot-val`. Existing run paths remain valid for
`--from-cache` and `--resume`, and `Code/fusion_pilot.py` also accepts the
same command-line arguments.
