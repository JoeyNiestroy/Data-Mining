# Preserving Pulmonary Nodule Characteristics with Variational Autoencoders

**Team:** Zoe Borja, Max Clements, Joseph Niestroy, and John Pendergrass

This project asks how much information about pulmonary nodules survives when a chest CT patch is compressed into a low-dimensional representation. We compare convolutional autoencoders (AEs) and variational autoencoders (VAEs) on the same patient splits and latent dimensions. We measure reconstruction fidelity and test whether the embeddings retain radiologist ratings for nodule texture and margin. A latent-conditioned diffusion decoder extends the reconstruction benchmark, and a standalone diffusion model provides a baseline for generating new patches.

## Data

We use chest CT scans and radiologist annotations from [LIDC-IDRI, hosted by The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/). Each model takes a single-channel, 2D axial patch of size 64 × 64 pixels.

1. Index CT DICOM headers by series and slice position. Use `pylidc` to group reader annotations that refer to the same nodule.
2. For the initial export, select the DICOM slice closest to the median annotated axial position and center the crop on the median reader centroid. For the expanded export, crop one patch for each annotated axial slice of a nodule, using the reader contours on that slice to locate the crop.
3. Convert DICOM intensities to Hounsfield units (HU), clip to [−1000, 400] HU, and rescale to [0, 1]. Save images as a float32 NumPy array of shape `(N, 1, 64, 64)` and write a matching metadata CSV with image indices, split assignments, identifiers, and available radiologist ratings.
4. Assign splits by patient in the initial export and reuse those assignments in the expanded export. All nodules and slices from a patient stay in one split.

| Split | Patients | Nodules in initial export | Patches in expanded export |
| --- | ---: | ---: | ---: |
| Train | 611 | 1,843 | 11,043 |
| Validation | 131 | 369 | 2,311 |
| Test | 132 | 437 | 2,440 |
| **Total** | **874** | **2,649** | **15,794** |

The initial export contains one patch per nodule. The expanded export contains multiple patches for nodules annotated on multiple slices.

## Models

| Model | Training objective | Reconstruction or sampling |
| --- | --- | --- |
| Convolutional AE | Pixel mean squared error (MSE) | Decode a deterministic latent vector. |
| Convolutional VAE | Pixel MSE plus a weighted KL divergence to a standard normal prior | Sample from the learned Gaussian posterior during training and decode its mean for benchmark reconstructions. |
| Latent-conditioned diffusion | Noise-prediction MSE plus an auxiliary coarse reconstruction MSE | Encode the input patch and condition a U-Net on its latent vector during DDIM sampling from Gaussian noise. |
| Standalone unconditional diffusion | Noise-prediction MSE | Generate patches by DDIM sampling from Gaussian noise using exponential moving average (EMA) weights. |

The first three models form the matched-bottleneck benchmark, using latent dimensions **32, 64, 256, and 1024** for 12 configurations. The standalone diffusion model has no encoder or per-image bottleneck and serves as a generation baseline alongside the VAE’s prior-sampling setup. Its noise-prediction loss is on a different scale from reconstruction MSE.

## Training

The benchmark grid uses PyTorch, AdamW with a learning rate of 3 × 10⁻⁴, batch size 64, base width 32, seed 42, and up to 100 epochs per run. It saves the checkpoint with the lowest validation objective and stops after 15 epochs without sufficient improvement. The grid sets the VAE KL weight to 10⁻⁴ and uses 100 training timesteps and 30 DDIM sampling steps for conditional diffusion. Training has run on UVA Rivanna GPUs, including an NVIDIA A6000.

### Preliminary training results

| Run | Data | Observed validation metric |
| --- | --- | --- |
| Initial VAE | One patch per nodule | Reconstruction MSE decreased from 0.05909 at epoch 1 to 0.03079 at epoch 5. |
| Larger VAE (~3.34M parameters) | All annotated slices | Reconstruction MSE decreased from 0.02171 at epoch 1 to 0.01611 at epoch 4. |
| Benchmark AE, latent dimension 32 (3.21M parameters) | All annotated slices | Reconstruction MSE decreased from 0.03656 at epoch 1 to 0.01373 at epoch 4. |
| Unconditional diffusion (~1.30M parameters) | All annotated slices | EMA noise-prediction MSE decreased from 0.4462 at epoch 1 to about 0.0558 by epoch 80. |

These values come from early validation logs.

## Evaluation

- **Reconstruction fidelity.** Score held-out patches using full-patch MSE and MAE, central 32 × 32 MSE, image-gradient MAE, and SSIM when scikit-image is installed. Report both patch averages and nodule averages, where each nodule contributes equally after averaging over its slices.
- **Preservation of nodule characteristics.** Average slice embeddings within each nodule and fit ridge regression probes for texture and margin. Select the regularization strength on validation nodules, refit on train plus validation, and compare test MAE against a constant median-rating baseline.
- **Generation.** The standalone diffusion run exports samples generated from Gaussian noise. Its sample previews and denoising loss document generative training, while the benchmark’s reconstruction and probe metrics measure how much information each latent representation retains.

## Held-out benchmark results

The full results are in `benchmark_comparison.csv`. Reconstruction MSE and SSIM are averaged over slices within each test nodule, then across nodules. Texture and margin columns report test MAE for ridge probes on nodule-averaged embeddings. The constant median-rating baselines are **0.679634 for texture** and **0.887872 for margin**.

| Run | Parameters | Nodule MSE ↓ | Nodule SSIM ↑ | Texture MAE ↓ | Margin MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ae_d32` | 3,211,937 | 0.008350 | 0.491107 | 0.827451 | 0.896356 |
| `vae_d32` | 3,343,041 | 0.008798 | 0.476571 | 0.829006 | 0.895092 |
| `diffusion_d32` | 3,898,658 | 0.176834 | 0.046285 | 0.862342 | 0.908899 |
| `ae_d64` | 3,474,113 | **0.007314** | **0.512050** | 0.812827 | 0.883355 |
| `vae_d64` | 3,736,321 | 0.009058 | 0.475248 | 0.836298 | 0.902187 |
| `diffusion_d64` | 4,164,930 | 0.197092 | 0.076370 | 0.848836 | 0.906597 |
| `ae_d256` | 5,047,169 | 0.007497 | 0.510836 | 0.775174 | 0.851433 |
| `vae_d256` | 6,096,001 | 0.011169 | 0.453671 | 0.821539 | 0.906542 |
| `diffusion_d256` | 5,762,562 | 0.167386 | 0.099139 | 0.785432 | 0.819213 |
| `ae_d1024` | 11,339,393 | 0.009192 | 0.469815 | 0.853476 | 0.912667 |
| `vae_d1024` | 15,534,721 | 0.013249 | 0.444046 | 0.798399 | 0.882708 |
| `diffusion_d1024` | 12,153,090 | 0.144551 | 0.110131 | **0.764124** | **0.816511** |

- **Reconstruction.** The 64-dimensional AE had the lowest MSE (0.007314) and highest SSIM (0.512050). At every matched latent dimension, the AE outperformed the VAE on both metrics, and both outperformed the latent-conditioned DDIM reconstructions.
- **Texture.** All 12 ridge probes had higher test MAE than the median-rating baseline.
- **Margin.** Five of the 12 ridge probes beat the median-rating baseline. The 1024-dimensional conditional diffusion encoder had the lowest margin MAE (0.816511), about 8.0% below the baseline.

## Model examples

### Autoencoder reconstructions

<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/5b5d3461-4f6a-42ce-b714-94002bd5b05b" />


### Variational autoencoder reconstructions

<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/659b687d-6ec1-47a6-abd7-41ac98f1a687" />



### Latent-conditioned diffusion reconstructions

<!-- Insert the conditional diffusion reconstruction grid here. -->

### Standalone unconditional diffusion samples

<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/8e11173e-0bff-4623-bb78-f4430bc51b56" />
## Running the pipeline

Use an environment with PyTorch, NumPy, pandas, Matplotlib, scikit-learn, pydicom, and pylidc. Install scikit-image for SSIM. The standalone diffusion trainer also uses Pillow and specifies PyTorch 2.6 or later.

### Prepare CT patches

Download LIDC-IDRI from TCIA and point the first command at the local DICOM directory. Run the commands from the repository root.

```bash
python extract_lidc_nodules_fixed.py \
  --dicom-root /path/to/LIDC-IDRI \
  --output ./data/lidc_one_slice

python extract_lidc_all_slices.py \
  --data ./data/lidc_one_slice \
  --dicom-index ./data/lidc_one_slice/dicom_index.csv \
  --output ./data/lidc_all_slices
```

The expanded export writes `nodule_images.npy` and `nodule_metadata.csv`, which the training scripts use together.

### Train and summarize the benchmark

```bash
# Train the 32-dimensional AE (grid task 0).
DATA=./data/lidc_all_slices bash run_lidc_grid.sh 0

# On Slurm, submit all 12 configurations.
mkdir -p logs
DATA=./data/lidc_all_slices sbatch lidc_grid.slurm

# Summarize completed runs and fit the rating probes on CPU.
python evaluate_lidc_benchmark.py --root ./data/lidc_all_slices/benchmark
```

Run either an individual grid task or the full Slurm array against a fresh output directory. The benchmark stops if the target run directory already contains a checkpoint. The Slurm script uses a conda environment named `lidc_vae` and may need cluster-specific account and partition settings.

Each benchmark run writes `best.pt`, `history.csv`, `metrics.json`, `per_patch_metrics.csv`, `all_latents.csv`, and `reconstructions.png` in its own run directory. The evaluation script writes `benchmark_comparison.csv`.

### Train the standalone generative baseline

```bash
python train_lidc_diffusion.py --data ./data/lidc_all_slices
```

Keep `lidc_diffusion_dataset.py` beside the trainer. The earlier VAE experiments use `train_lidc_vae.py` and `train_lidc_vae_large.py`.

## Dataset citation

Armato, S. G., III, et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans.* Medical Physics, 38(2), 915–931. [Paper](https://doi.org/10.1118/1.3528204) · [TCIA dataset DOI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX)

