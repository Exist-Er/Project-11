# Project 50 Phase II implementation

Run these commands in fish from the project root.

```fish
cd /path/to/Project50
.venv/bin/python Code/main.py audit
```

The audit reads all masks and checks filenames, split overlap by sample ID, image headers, dimensions, mask palettes, and directional union. Preview images use validation pairs by default. The benchmark uses the supplied `label` masks. The audit does not compare image hashes across splits or independently date each tile.

| Meaning | S2Looking data |
| --- | --- |
| Before | `Image2` |
| After | `Image1` |
| New construction | Blue in `label1` |
| Demolition | Red in `label2` |
| Binary benchmark | White foreground in `label` |

Figure 2 in the [S2Looking paper](https://doi.org/10.3390/rs13245094) displays the later image first. For local visual checks, validation pair 3431 shows construction appearing in `Image1`, and pair 1819 shows a roof appearing only in `Image2` at a demolition annotation. Both directions can be present at an individual pixel. The model uses independent sigmoid outputs.

## Train and validate

The baseline and reviewer require Python with PyTorch, torchvision, Pillow, NumPy, and Matplotlib. The CPU checks used the existing `.venv/bin/python`. Commands below assume a Python environment with those packages active.

```fish
source .venv/bin/activate.fish

python Code/main.py train --mode overfit --device cpu --size 192 --batch-size 2 \
  --epochs 250 --learning-rate 0.002 --threshold 0.35
python Code/main.py train --mode pilot --device cuda --size 256 --batch-size 4 --epochs 15
```

The overfit run trains and scores the same two labelled pairs. The pilot trains one complete epoch and scores all 500 validation pairs. The pilot summary estimates the full 15-epoch runtime from both training and validation. After a pilot within budget, use `--mode baseline` with the same resolution, batch size, and epoch count. Each training run logs its measured epochs and saves the checkpoint with highest changed-class F1 on the scoring split.

The corrected sanity run passed in 60 steps at 192 × 192. The full-split CPU pilot estimated 178.52 minutes for 15 epochs. The RTX 3050 pilot used 256 × 256 inputs and batch size 4. Its measured training and validation took 311.78 seconds, giving a 15-epoch estimate of 77.94 minutes. The full RTX 3050 run completed all 15 epochs in 75.06 minutes. It trained from random initialization on 3,500 pairs and selected epoch 13 by changed-class F1 on the 500 validation pairs at the training threshold of 0.50.

```fish
python Code/main.py evaluate --split val --checkpoint "$CHECKPOINT"
python Code/main.py evaluate --split test --checkpoint "$CHECKPOINT" --calibration "$VALIDATION_SUMMARY"
```

Use `set -g CHECKPOINT` followed by the selected baseline checkpoint path. After validation, use `set -g VALIDATION_SUMMARY` followed by the path to the validation run's `summary.json`. The evaluator calibrates one common threshold on validation, exports visual examples of its largest false-positive and false-negative counts, and requires that calibration for test scoring with the same checkpoint. Error previews show the before image, the after image, and the after image overlaid with pink false positives and blue false negatives.

### Completed ResNet-18 baseline

Validation selected a threshold of 0.20. The same epoch 13 checkpoint and threshold were used for all 1,000 test pairs. Both splits were scored at the native 1024 × 1024 resolution against the supplied binary labels.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Changed F1 | 47.34% | 41.40% |
| Changed IoU | 31.01% | 26.10% |
| Changed precision | 47.10% | 39.71% |
| Changed recall | 47.57% | 43.23% |
| Macro F1 | 73.30% | 70.32% |
| Construction F1 | 48.65% | 44.12% |
| Demolition F1 | 36.83% | 30.22% |
| Mean absolute changed-area error, pixels per pair | 7,002.9 | 7,964.1 |

- [Training run and checkpoint selection](../Runs/20261122T093559824716Z_resnet18_baseline/summary.json)
- [Validation calibration and error examples](../Runs/20261122T111218009108Z_resnet18_evaluate-val/summary.json)
- [Test evaluation](../Runs/20261122T111319686308Z_resnet18_evaluate-test/summary.json)

The two largest false-negative examples in the full baseline validation run are pairs 3549 and 3431. The evaluator recorded 168,391 and 64,133 missed pixels, respectively. The two largest false-positive examples are pairs 854 and 1078.

### Earlier CPU pilot

The CPU pilot started before the date-order correction. Its chronological checkpoint preserves the learned function by negating the input weights for the signed-difference channels of each lateral projection. The converted checkpoint's logits matched exactly on four validation pairs under the corrected image order. Its run summary retains the original history and checkpoint provenance.

The chronological pilot selected 0.30 on validation and reached changed F1 0.348. Validation cases 2046 and 4209 show false alarms around buildings visible on both dates under a strong brightness change. Cases 3431 and 3549 show missed portions of large new roofs.

| Pilot result | Validation | Test |
| --- | ---: | ---: |
| Changed F1 | 0.348 | 0.298 |
| Changed IoU | 0.211 | 0.175 |
| Changed precision | 0.337 | 0.279 |
| Changed recall | 0.360 | 0.320 |
| Macro F1 | 0.669 | 0.644 |
| Mean absolute changed-area error, pixels per pair | 10,326.4 | 10,265.5 |
| Construction F1 | 0.365 | 0.322 |
| Construction precision | 0.375 | 0.304 |
| Demolition F1 | 0.261 | 0.214 |
| Inference and logit resizing, seconds | 27.09 | 55.41 |
| Total evaluation, seconds | 61.79 | 113.32 |

## Reviewer and experiments

Start the Reviewer from the project root, then select a model and inference run in the browser.

```fish
.venv/bin/python Code/main.py reviewer
```

To preselect the completed ResNet-18 baseline with its validation calibration, pass both paths.

```fish
set -g CHECKPOINT Runs/20261122T093559824716Z_resnet18_baseline/checkpoints/best.pt
set -g VALIDATION_SUMMARY Runs/20261122T111218009108Z_resnet18_evaluate-val/summary.json
.venv/bin/python Code/main.py reviewer --checkpoint "$CHECKPOINT" --calibration "$VALIDATION_SUMMARY"
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Load a validation pair or upload two co-registered images on the same pixel grid. Optional directional annotations must be native-grid mask PNGs. Click vertices on the after image, then screen the polygon. The region denominator is the pixel count of the full eight-connected construction component. A pixel on the rasterized polygon boundary is treated as inside. Reviewers supply the permitted area independently. The result identifies potential encroachment from predicted new construction for human review.

The Experiments view reads saved metrics and epoch history from `Runs/`. Use Replay or the epoch slider to inspect recorded curves. The view reports the scoring split so the overfit results can be interpreted as a sanity check.

## Published models

**Completed benchmark: ChangeFormer MiT-B0.** The run used the S2Looking-trained Open-CD configuration `changeformer_mit-b0_512x512_1M_s2looking.py` and its matching checkpoint from Sven Ligensa’s benchmark. This is a third-party training of ChangeFormer. For architecture and original experiments, cite Bandara and Patel (IGARSS 2022). [Benchmark configuration and provenance](https://github.com/SvenLigensa/building-change-detection) · [Checkpoint source](https://github.com/SvenLigensa/building-change-detection/blob/main/models/model_checkpoints.txt) · [Original repository](https://github.com/wgcban/ChangeFormer)

Both runs scored all 1,000 S2Looking test pairs against the supplied binary masks on the original 1024 × 1024 grid. ResNet-18 was trained locally from scratch, and ChangeFormer used published weights. ChangeFormer produces one binary change mask per pair. Construction and demolition scores are available for the directional ResNet-18 baseline.

| Test metric | ResNet-18 | ChangeFormer MiT-B0 |
| --- | ---: | ---: |
| Changed F1 | 41.40% | 64.77% |
| Changed IoU | 26.10% | 47.89% |
| Changed precision | 39.71% | 73.65% |
| Changed recall | 43.23% | 57.80% |
| Macro F1 | 70.32% | 82.19% |
| Mean absolute changed-area error, pixels per pair | 7,964.1 | 5,046.0 |

The CUDA export took 220.38 seconds, including 206.10 seconds in the inferencer. Scoring the saved masks took 3.18 seconds. [CUDA export summary](../Runs/20261122T212216737374Z_changeformer-mit-b0_export-test/summary.json) · [ChangeFormer test evaluation](../Runs/20261122T212557178204Z_changeformer-mit-b0_evaluate-test/summary.json)

The common binary evaluator takes one 8-bit grayscale PNG per sample, named `<sample-id>.png`, with values 0 and 255 and the original image dimensions. It rejects missing IDs, unexpected IDs, and mismatched grids.

```fish
python Code/main.py evaluate --split test --predictions "$MASKS_DIR" \
  --model changeformer-mit-b0 --metadata "$EXPORT_SUMMARY"
```

Run `Code/export_opencd.py` in an environment with Open-CD installed. The published `changeformer.pth` and the fully resolved configuration extracted from its checkpoint metadata are in `Models/ChangeFormer/`. Start with one validation pair to check model loading, inference, and native-grid export. The first command uses CPU. The full benchmark defaults to `cuda:0`. [Open-CD installation](https://github.com/likyoo/open-cd/blob/main/docs/install.md) · [Open-CD inference documentation](https://github.com/likyoo/open-cd/blob/main/docs/inference.md)

```fish
set -g OPENCD_CONFIG 'Models/ChangeFormer/changeformer_mit-b0_512x512_1M_s2looking.py'
set -g PUBLISHED_CHECKPOINT 'Models/ChangeFormer/changeformer.pth'
set -g PUBLISHER_URL 'https://github.com/SvenLigensa/building-change-detection/blob/main/models/model_checkpoints.txt'
python Code/export_opencd.py --split val --model changeformer-mit-b0 --sample-id 3431 --device cpu \
  --config "$OPENCD_CONFIG" --checkpoint "$PUBLISHED_CHECKPOINT" \
  --checkpoint-source "$PUBLISHER_URL"

python Code/export_opencd.py --split test --model changeformer-mit-b0 --evaluate \
  --config "$OPENCD_CONFIG" --checkpoint "$PUBLISHED_CHECKPOINT" \
  --checkpoint-source "$PUBLISHER_URL"
```

The full command saves the export and its provenance under `Runs/`, then writes a separate evaluation run. Open Experiments and select the `changeformer-mit-b0_evaluate-test` entry to view changed-class metrics. If scoring needs to be retried, use the standalone evaluator above with the paths printed by the exporter.

BiT in the S2Looking paper's Table 3 is a paper-reported reference with changed F1 0.6185, precision 0.7264, and recall 0.5385. The [official BiT quick start](https://github.com/justchenhao/BIT_CD) documents a LEVIR-CD checkpoint. The [SChanger authors publish S2Looking checkpoint files](https://huggingface.co/Zy-Zhou/schanger/tree/main) and describe their [256 × 256 tile evaluation protocol](https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md). A SChanger export would have to reassemble those tiles on each original grid before common scoring.

The CUDA smoke test exported validation pair 3431 at the original resolution. The full CUDA run exported and scored all 1,000 test pairs.

## Source and contribution notes

- Dataset and directional semantics come from [S2Looking](https://github.com/S2Looking/Dataset) and [Shen et al., 2021](https://doi.org/10.3390/rs13245094).
- The baseline uses torchvision's ResNet-18 encoder with random initialization. It applies shared signed and absolute feature differencing, a shared segmentation decoder, and binary cross-entropy plus soft Dice. The directions exchange when the input order reverses.
- Codex assisted with the audit, model, training, evaluation, and reviewer implementation and local verification from the Project 50 coding prompt. The course's source and contribution log calls for prompt-wise disclosure of AI assistance.
