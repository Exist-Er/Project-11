# Project 50 AnyChange validation pilot

The pilot tests whether ChangeFormer-guided AnyChange finds separate changed buildings at a similar extra false-alert rate to lowering the ChangeFormer threshold. It uses only S2Looking validation images and the original binary ChangeFormer checkpoint.

## Prepared runs

- [One-pair smoke test](../Runs/20261122T235849849265Z_changeformer-anychange_validation-smoke/config.json) uses pair 3431 and an after-image point at `(294, 674)`.
- [Fixed sample](../Runs/20261122T235925867236Z_changeformer-anychange_validation-pilot/config.json) contains 25 pairs selected with seed 50. Visual inspection assigned 19 prompt dates, marked three ambiguous prompts as skipped, and left three pairs without a seed. All 25 pairs contribute to the comparison.
- [ChangeFormer-only controls](../Runs/20261122T235925867236Z_changeformer-anychange_validation-pilot/changeformer-only-report.md) cover the baseline and eight lower thresholds. The AnyChange comparison is pending.

Use each run’s `prompt-previews/` and `prompt-dates.csv` to review the dates. Choose `before`, `after`, or `skip` from the imagery. The script checks the saved coordinates against `seeds.json`.

## Run the comparison

Use a separate Python environment for AnyChange. Install a compatible PyTorch and torchvision pair using the official PyTorch installer, then install `torchange==0.0.4`, `safetensors`, `opencv-python`, `matplotlib`, and `pycocotools` in that environment. The pinned torchange package bundles its SAM code and declares its other dependencies. Verify that the import below succeeds. [PyTorch installer](https://pytorch.org/get-started/locally/) · [torchange](https://pypi.org/project/torchange/0.0.4/)

```fish
.venv-anychange/bin/python -c 'from torchange.models.segment_any_change import AnyChange; import torch; print(torch.cuda.is_available())'
```

Save the official ViT-B weights at `Models/AnyChange/sam_vit_b_01ec64.pth`. Run the smoke test first. Successful proposal generation and scoring write `proposals.json`, `per-pair.json`, `report.md`, and `overlays/` inside the run. CUDA is selected by the upstream runtime when available. [Official SAM checkpoints](https://github.com/facebookresearch/segment-anything#model-checkpoints)

```fish
set smoke Runs/20261122T235849849265Z_changeformer-anychange_validation-smoke
set pilot Runs/20261122T235925867236Z_changeformer-anychange_validation-pilot
set sam Models/AnyChange/sam_vit_b_01ec64.pth

.venv-opencd/bin/python Code/anychange_pilot.py run "$smoke" \
  --anychange-python .venv-anychange/bin/python --sam-checkpoint "$sam"
and .venv-opencd/bin/python Code/anychange_pilot.py run "$pilot" \
  --anychange-python .venv-anychange/bin/python --sam-checkpoint "$sam"
```

To prepare a new sample, run `prepare --count 25 --seed 50` with the same Python interpreter. The default is one prompt per pair from the largest component scoring at least 0.80 with at least 64 pixels. The lower-threshold controls reuse the same native-grid score files.

## Scoring rules

- The baseline uses foreground scores strictly greater than 0.50, matching the published argmax. Reference objects are eight-connected components of the binary annotation, used as building-instance proxies.
- Baseline matches use one-to-one maximum-cardinality matching at IoU ≥ 0.50 and are held fixed for every method. A distinct addition receives recovery credit only against a reference left unmatched by the baseline.
- AnyChange proposals with IoU ≥ 0.80 against a baseline or retained proposal are duplicates. A proposal overlapping an existing detection by IoU ≥ 0.30 or covering at least half of the smaller mask counts as a boundary candidate. For the lower-threshold control, components connected to an original detection count as extensions, including merges. Pixel metrics include the full predicted mask.
- Unmatched distinct additions count as extra false alerts. Boundary extension counts and IoU improvements are tracked separately. The report compares operating points within 0.20 extra false alerts per image and shows the gap to the nearest sampled threshold.
