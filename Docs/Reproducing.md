# Reproducing the project

Project status: academic evaluation completed; research and development on hiatus.

The lock files under `requirements/` are snapshots of the three working Linux environments on 2026-11-27. They contain exact installed package versions, including hardware-specific packages. They are environment records; a fresh installation was not validated. Install PyTorch/torchvision using the [official installer](https://pytorch.org/get-started/locally/) for the GPU or CPU available to you rather than assuming the saved CUDA wheel is compatible.

| Environment | Python | Observed PyTorch / torchvision | Purpose |
| --- | --- | --- | --- |
| .venv | 3.12 | 2.15.0 / 0.29.2 | Reviewer, ResNet and fusion |
| .venv-opencd | 3.10 | 2.0.0+cu117 / 0.15.1+cu117 | ChangeFormer; Open-CD pinned to the commit in the lock |
| .venv-anychange | 3.11 | 2.5.1+cu124 / 0.20.1+cu124 | Optional AnyChange experiments |

For the main environment, create a Python 3.12 virtual environment, install a matching PyTorch and torchvision pair, then install NumPy, Pillow, Matplotlib and Transformers (RF-DETR functionality requires the Transformers version in the lock). For Open-CD, follow its [official installation guide](https://github.com/likyoo/open-cd/blob/main/docs/install.md) for compatible MMCV binaries and install the recorded Git revision. For AnyChange see [AnyChange-Pilot.md](AnyChange-Pilot.md). Consult the lock files for other installed packages.

## Data and weights

- Download S2Looking from the [official dataset repository](https://github.com/S2Looking/Dataset) and extract to `Data/S2Looking/{train,val,test}/`. Each split contains Image1, Image2, label, label1 and label2.
- Audit the dataset with `.venv/bin/python Code/main.py audit`.
- Obtain the S2Looking ChangeFormer weights and matching resolved Open-CD config from the [benchmark publisher](https://github.com/SvenLigensa/building-change-detection/blob/main/models/model_checkpoints.txt). The project expected `Models/ChangeFormer/changeformer.pth` and `Models/ChangeFormer/changeformer_mit-b0_512x512_1M_s2looking.py`. The original run extracted the resolved config from the checkpoint metadata. Match the SHA-256 hashes recorded in the binary ChangeFormer run config before comparing results.
- RF-DETR and optional SAM download instructions are in the README and AnyChange guide.
- The private backup includes the 20-epoch full-data residual fusion checkpoint (60.12% binary F1 at threshold 0.50 on the 250-pair validation evaluation subset), both directional ChangeFormer checkpoints and their resolved config, and the exact RF-DETR model files used by fusion. The original published binary checkpoint is needed only for training or reproducing the published binary benchmark.
- After extracting or relocating the private backup, run `python Code/restore_checkpoints.py`. It verifies the model/config hashes and relocates the runtime JSON records. It is safe to rerun.
- The Reviewer exposes the retained directional ChangeFormer checkpoints after the validation dataset and Open-CD environment are restored. Fusion is saved as an experimental checkpoint, with its recorded thresholds and upstream weights. A public Git clone contains the source and historical results; obtain permitted assets and train your own weights if needed.
- Run `.venv/bin/python Code/main.py reviewer` once compatible checkpoints and data are present.
- Run `.venv/bin/python -m unittest discover -s tests -v` for the regression suite.

## Storage and resuming

The original workspace retains the extracted data and environments until manually removed. The private checkpoint backup contains only the selected weights and their dependencies, plus historical records in Results/. Duplicate dataset ZIPs were removed after checking every dataset file against the archive member's size and CRC. Keep another backup of any irreplaceable trained weights outside this repository. Fusion feature caches are generated outputs and have been cleared. To continue fusion training, regenerate the frozen input caches; prior --from-cache and --resume commands require those caches and cannot be used directly against the cleaned runs. The existing final weights and metrics remain available.

The exported run metadata is historical evidence. Machine-specific paths in the publication copy are replaced with a project-relative placeholder. They require regeneration or relocation for actual inference/calibration. The original local run records retain their exact values.
