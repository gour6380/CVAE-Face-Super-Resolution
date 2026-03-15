# CVAE Face Super-Resolution

This project implements a conditional variational autoencoder (CVAE) for face super-resolution. The system learns to reconstruct `512x512` face images from paired `128x128` thumbnails, with the goal of preserving identity, pose, and coarse color structure while generating plausible high-resolution detail. The full project source is hosted at [CVAE-Face-Super-Resolution](https://github.com/gour6380/CVAE-Face-Super-Resolution).

## Project Definition

The generative task is conditional face super-resolution. Instead of unrestricted image synthesis, the model learns a conditional distribution over plausible high-resolution reconstructions given a low-resolution face input. In this repository, the notebook and Python modules implement a CVAE pipeline that maps paired `128x128` face thumbnails to `512x512` reconstructions.

## Method and Evidence

### Dataset

- The notebook uses an FFHQ-derived paired face dataset distributed through a public [Google Drive folder](https://drive.google.com/drive/folders/1WocxvZ4GEZ1DI8dOz30aSj2zT6pkATYS).
- Low-resolution inputs come from `128x128` thumbnails and high-resolution targets are prepared as `512x512` images for paired supervision.
- Notebook inspection confirms `70,000` valid image pairs.

### Dataset Integrity

- Train, validation, and test manifests contain `56,000 / 7,000 / 7,000` samples.
- Cross-split overlap is `0`.
- Missing LR paths: `0`.
- Missing HR paths: `0`.
- Sampled size validation passed `5,000 / 5,000` checked pairs.

### Model Design

- Architecture: conditional encoder + posterior encoder + FiLM-conditioned decoder.
- Model class: `CVAE_SR`.
- Trainable parameters: `2,278,723`.
- Loss: `L1(reconstruction, target) + beta * KL(q || p)`.

### Training Setup

- `beta = 0.01`
- Optimizer: `AdamW`
- Scheduler: `ReduceLROnPlateau`
- Training length in the current saved rerun: `10` epochs
- Hardware used in the saved run: Apple Silicon `mps`

### Quantitative Results

- Best validation total loss: `0.03168`
- Mean test `L1`: `0.03183`
- Mean test `MSE`: `0.003394`

### Current Notebook Run

- Preflight test result: `17` tests passed in `76.60s`
- Notebook display images exported: `10`
- Saved evaluation sample panels: `1`
- Saved inference outputs: `15`

### Qualitative Findings

- Reconstructions generally preserve identity, head pose, lighting direction, and broad color balance.
- The model behaves conservatively rather than aggressively sharpening uncertain detail.
- Hair, glasses, thin facial edges, and textured backgrounds remain visibly smoother than the ground-truth high-resolution targets.

## Responsible Use

- Because the training data is face-specific, uneven representation across skin tone, age, pose, lighting, or accessories could lead to uneven reconstruction quality.
- The outputs can look believable even when facial detail is smoothed or hallucinated, so the reconstructions should not be treated as guaranteed ground truth.
- A repeatable face-enhancement pipeline can be misused in surveillance, doxxing, or identification contexts.
- Any practical use should keep the original low-resolution image alongside the reconstruction and clearly label the output as AI-enhanced.

## Repository Layout

This README lists only tracked project assets that are part of the repository:

- `generative_model.ipynb`: end-to-end notebook with dataset bootstrap, inspection, training, evaluation, inference, and project analysis.
- `models.py`: CVAE architecture definition.
- `train.py`: training configuration, runtime selection, loss computation, checkpointing, and training loop.
- `evaluate.py`: evaluation pipeline with aggregate and per-image metrics.
- `infer.py`: batch inference for low-resolution face inputs.
- `dataset.py`: paired dataset and dataloader utilities.
- `transform.py`: preprocessing and normalization helpers.
- `build_manifest.py`: paired LR/HR manifest creation and split generation.
- `resize_images.py`: image resizing pipeline for dataset preparation.
- `check_image_sizes.py`: dataset size-distribution verification utility.
- `logger.py`: logging and TensorBoard helpers.
- `tests/`: automated tests for the notebook pipeline and supporting modules.
- `requirements.txt`: reproducible Python dependency list.
- `Generative_AI_Analysis_Report.pdf`: final written analysis and ethics report.

## Reproducibility

This project targets Python `3.13`. On macOS with Apple Silicon, the training code automatically prefers `mps` when available.

```bash
python3.13 -m venv env
source env/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
jupyter notebook generative_model.ipynb
```

After dependencies are installed, run the notebook from top to bottom to reproduce the documented workflow. The notebook is designed to bootstrap the public dataset, inspect the paired splits, run or reuse training artifacts, evaluate the best checkpoint, and generate inference samples.

## Script Entrypoints

The repository also exposes the main steps as standalone Python entrypoints:

```bash
python build_manifest.py --lr-dir <low_res_dir> --hr-dir <high_res_dir> --manifests-dir <manifest_dir>
python resize_images.py --source-dir <input_dir> --output-dir <output_dir> --target-width <width> --target-height <height>
python check_image_sizes.py --source-dir <image_dir> --recursive
python train.py --train-manifest <train_csv> --val-manifest <val_csv> --test-manifest <test_csv>
python evaluate.py --checkpoint <checkpoint_path> --split <val_or_test>
python infer.py --checkpoint <checkpoint_path> --input <image_or_dir> --output <output_dir>
```

These commands support the same pipeline stages used by the notebook: data preparation, manifest generation, training, evaluation, and inference.

## Project Outputs

- GitHub repository: [CVAE-Face-Super-Resolution](https://github.com/gour6380/CVAE-Face-Super-Resolution)
- Run locally: [Reproducibility](#reproducibility)
- End-to-end workflow: [generative_model.ipynb](./generative_model.ipynb)
- CLI workflow: [Script Entrypoints](#script-entrypoints)
- Report deliverable: [Generative_AI_Analysis_Report.pdf](./Generative_AI_Analysis_Report.pdf)
- Artifact root: [`artifacts/vae_sr/`](./artifacts/vae_sr/)
- Checkpoints: `2` files in [`artifacts/vae_sr/checkpoints/`](./artifacts/vae_sr/checkpoints/) ([best.pt](./artifacts/vae_sr/checkpoints/best.pt), [latest.pt](./artifacts/vae_sr/checkpoints/latest.pt))
- Training metrics: `2` files in [`artifacts/vae_sr/metrics/`](./artifacts/vae_sr/metrics/) ([train_summary.json](./artifacts/vae_sr/metrics/train_summary.json), [train_metrics.csv](./artifacts/vae_sr/metrics/train_metrics.csv))
- Evaluation outputs: `3` files in [`artifacts/vae_sr/evaluation/`](./artifacts/vae_sr/evaluation/) ([test_metrics_summary.json](./artifacts/vae_sr/evaluation/test_metrics_summary.json), [batch_001.png](./artifacts/vae_sr/evaluation/samples/batch_001.png))
- Inference outputs: `15` PNG files in [`artifacts/vae_sr/inference/`](./artifacts/vae_sr/inference/) ([49857_sr.png](./artifacts/vae_sr/inference/49857_sr.png))
- Notebook-exported outputs: `11` files in [`artifacts/vae_sr/notebook_outputs/`](./artifacts/vae_sr/notebook_outputs/), consisting of `10` displayed image exports plus [manifest.json](./artifacts/vae_sr/notebook_outputs/manifest.json)
- Notebook output breakdown: `6` inspection previews in [`artifacts/vae_sr/notebook_outputs/inspection/`](./artifacts/vae_sr/notebook_outputs/inspection/), `1` loss-curve figure in [training/loss_curves.png](./artifacts/vae_sr/notebook_outputs/training/loss_curves.png), `1` copied evaluation display image in [evaluation/display_sample_01_batch_001.png](./artifacts/vae_sr/notebook_outputs/evaluation/display_sample_01_batch_001.png), `1` zoomed evaluation view in [evaluation/display_sample_01_batch_001_zoom.png](./artifacts/vae_sr/notebook_outputs/evaluation/display_sample_01_batch_001_zoom.png), and `1` inference grid in [inference/inference_grid.png](./artifacts/vae_sr/notebook_outputs/inference/inference_grid.png)
- Logs: `1` file in [`artifacts/vae_sr/logs/`](./artifacts/vae_sr/logs/) ([vae_sr_20260314_172209.log](./artifacts/vae_sr/logs/vae_sr_20260314_172209.log))
