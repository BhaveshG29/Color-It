# Color-It

![python_shield](https://img.shields.io/badge/python-3.12%2B-blue?label=python&color=blue) ![PyTorch](https://img.shields.io/badge/pytorch-2.15%2B-blue?logo=pytorch&logoColor=red&label=PyTorch&color=red) ![GitHub License](https://img.shields.io/github/license/BhaveshG29/Color-It)

[![Static Badge|120](https://img.shields.io/badge/-Weights-blue?style=flat&logo=Hugging%20Face&labelColor=grey)](https://huggingface.co/Bhavesh-G/Color-It)  |   [![Static Badge|100](https://img.shields.io/badge/-Paper-green?style=flat&logo=Overleaf&labelColor=white)](https://github.com/BhaveshG29/Color-It/blob/main/report.pdf)

---
## Overview
**Color-It** is an Img2Img conditional GAN (pix2pix-style) for automatic image colorization: given a grayscale image, it predicts the color.

- The generator is a U-Net that takes the lightness channel $L$ of a grayscale image and predicts the two CIELAB chroma channels $ab$.
- A spectral-normalized discriminator, trained with the least-squares GAN (LSGAN) objective, judges $(L, ab)$ pairs.
- Four models were trained on the STL-10 unlabeled split (100,000 images, 96×96), differing only in the reconstruction loss: L1, and Huber with $\delta \in \lbrace 1, 2, 4 \rbrace$ (Lab units).

## Results

![Colorization of five randomly chosen images](misc/train_comparison.png)

_Five randomly selected images_

Validation progress across epochs is in `misc/<model>/epochs.gif`.

## Repository Structure

```text
.
├── misc
│   ├── Huber-1
│   │   ├── test
│   │   ├── train_random5
│   │   └── val_imgs
│   ├── Huber-2
│   │   ├── test
│   │   ├── train_random5
│   │   └── val_imgs
│   ├── Huber-4
│   │   ├── test
│   │   ├── train_random5
│   │   └── val_imgs
│   └── L1
│       ├── test
│       ├── train_random5
│       └── val_imgs
└── src
    ├── colorimetry_lib.py
    ├── dataset.py
    ├── __init__.py
    ├── __main__.py
    ├── metrics.py
    └── model.py
```

### Source Code

_(Inside `src/` folder)_

| File                 | Purpose                                                                                                                                                                                                                                                      |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `__main__.py`        | Main training script; ties the other modules together. All hyper-parameters live in `TrainConfig`.                                                                                                                                                           |
| `model.py`           | `Generator` (G) and `Discriminator` (D) architectures, and `weight_initializer`, which initializes G and D with $\mathcal{N}(0, 0.02^2)$.                                                                                                                    |
| `colorimetry_lib.py` | Custom color-conversion library in PyTorch: sRGB ↔ linear RGB ↔ XYZ ↔ CIELAB (D65), grayscale conversion, Lab normalization, and `image_builder`, which builds the training inputs and targets from an RGB batch.                                            |
| `dataset.py`         | STL-10 unlabeled loader. Reads the binary file through a memory map, downloads it via torchvision if missing, and splits it into train/val/test with a seeded permutation (`split_dataset`). Random horizontal flip ($p = 0.25$) on the training split only. |
| `metrics.py`         | Loss functions via `LossFunc` (LSGAN loss + L1/Huber reconstruction loss) and Custom metrics via `ImageComparison` (MAE, MSE, PSNR, SSIM, $\Delta E_{76}$, $\Delta E_{00}$).                                                                                 |
| `__init__.py`        | Package exports.                                                                                                                                                                                                                                             |

### Miscellaneous Files

_(Inside `misc/` folder)_

|File|Purpose|
|---|---|
|`metrics_plot.py`|Plots training/validation curves from `logs/checkpoint.pth`.|
|`gif_creator.py`|Turns the per-epoch validation images into `epochs.gif`.|
|`<model>/`|Per-model outputs: `epochs.gif`, `metrics.png`, per-epoch validation images (`val_imgs/`), and sample colorizations on test (`test/`) and training (`train_random5/`) images.|

## Colorimetry

### Why CIELAB?

The models never see RGB. Everything happens in CIELAB ($Lab$), for three reasons:
- **Lightness and color are separate.** $L$ is lightness; $a$ (green–red) and $b$ (blue–yellow) carry the color. A grayscale image already contains $L$, so the network only has to predict $ab$: two channels instead of three, and the image's structure and brightness are kept exactly.
- **Distances mean something.** Lab is designed to be roughly perceptually uniform, so a Euclidean distance between two Lab colors ($\Delta E$) tracks how different they look. RGB distances do not.
- **Device independence.** Lab is defined through CIEXYZ and a reference white, not through a particular screen.

### Conventions
- **Working space:** Standard RGB (sRGB), its the standard space of 8-bit images on the web and on consumer displays.
- **Reference white:** D65 $(X_r, Y_r, Z_r) = (0.95047, 1.0, 1.08883)$, the white point of sRGB.
- **Constants:** $\epsilon = 216/24389$, $\kappa = 24389/27$ (the exact values the CIE standard intends). Matrices and constants follow [Bruce Lindbloom](http://www.brucelindbloom.com/).

### Conversion: sRGB → linear RGB → XYZ → Lab

**1. sRGB → linear RGB** (undo the gamma companding; $V \in \lbrace R, G, B \rbrace$ companded, $v \in \lbrace r, g, b \rbrace$ linear):
$$
v = \begin{cases} V / 12.92, & V \le 0.04045 \\ \left(\dfrac{V + 0.055}{1.055}\right)^{\gamma}, & \text{otherwise} \end{cases}
$$

**2. Linear RGB → XYZ** (sRGB, D65):
$$
\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} =
\begin{bmatrix} 0.4124564 & 0.3575761 & 0.1804375 \\ 0.2126729 & 0.7151522 & 0.0721750 \\ 0.0193339 & 0.1191920 & 0.9503041 \end{bmatrix}
\begin{bmatrix} r \\ g \\ b \end{bmatrix}
$$

**3. XYZ → Lab**, with $x_r = X/X_r$, $y_r = Y/Y_r$, $z_r = Z/Z_r$:

$$
f(t) = \begin{cases} t^{1/3}, & t > \epsilon \\ \dfrac{\kappa t + 16}{116}, & \text{otherwise} \end{cases}
\qquad
L = 116 f(y_r) - 16, \quad a = 500\big(f(x_r) - f(y_r)\big), \quad b = 200\big(f(y_r) - f(z_r)\big)
$$

The inverse path (Lab → XYZ → linear RGB → sRGB) uses the inverse of each step and is how generated images are turned back into RGB.

**Grayscale:** $\text{Gray} = 0.2126R + 0.7152G + 0.0722B$, applied to sRGB values. This formula is specific to sRGB.

## Data Pipeline

### Loading STL-10 Dataset

**Issue:** torchvision's `STL10` class reads the whole split into memory when it is constructed; for the unlabeled split that is about 2.76 GB of memory. 

**My Solution:** My `dataset.py` implementation avoids this:
- `_prepare_unlabeled_file` uses torchvision's own download and MD5-check utilities, but never constructs `STL10`.
- `Dataset_Class` opens `unlabeled_X.bin` with `np.memmap` (read-only). Images are read from disk only when indexed, and each DataLoader worker opens its own mapping, while the OS shares the page cache.
- Each image is transposed to the same orientation torchvision returns and converted from `uint8` to `float32` in $[0, 1]$ directly, without going through PIL.
- If the memory map cannot be set up, the loader falls back to torchvision's `STL10`.
### Dataset Class
The first version of `Dataset_Class` was an `IterableDataset`. A DataLoader cannot shuffle an `IterableDataset`, so every epoch saw identical batches in the same order.  Thus, causing overfitting.`Dataset_Class` is now a map-style `Dataset`, and the training DataLoader uses `shuffle=True`, so batches are re-drawn every epoch, reduces the chance of overfit.
### Splits and augmentation
`split_dataset` shuffles the 100,000 indices with a seeded `torch.randperm` and cuts them into train/val/test. Default settings use seed as 42 and split-ratios as $(0.80, 0.05, 0.15)$, i.e. 80,000 / 5,000 / 15,000 images. Only the training split gets a random horizontal flip ($p = 0.25$).
### From RGB batch to model input
`Custom_Collator` only stacks the RGB images (and their indices). The color conversion happens per batch on the GPU, inside the training and validation loops, through `image_builder`:

```text
RGB batch ──┬──► Grayscale ──► repeat to 3 channels ──► Lab ──► L_gray, ab_gray
            │
            └──────────────────────────────────────────► Lab ──► ab_rgb
```

All channels are normalized: $L/100$ and $ab/128$.

|Tensor|Built as|Used for|
|---|---|---|
|Generator input|$[L_{gray}, ab_{gray}]$|G reads only $L_{gray}$|
|Target ("real")|$[L_{gray}, ab_{rgb}]$|Reconstruction loss and D's real samples|
|Generator output ("fake")|$[L_{gray}, \hat{ab}]$|Reconstruction loss and D's fake samples|

The target keeps $L_{gray}$ rather than the original image's $L$, because the generator never predicts $L$. Thus, the discriminator could have easily differentiate between the two images using only the L channel. This implementation does not cause much difference when rebuilding the image.

> [!WARNING]
> The sRGB ↔ linear-RGB conversion in `colorimetry_lib.py` uses $\gamma = 1.09$ instead of the usual 2.2 or 2.4. All Lab values, and therefore all Lab-space metrics, follow from this choice. See the [paper](https://github.com/BhaveshG29/Color-It/blob/main/report.pdf) for the reasoning.

## Model Architecture

Both networks work on normalized CIELAB and are **Spatially Independent**: they accept any image with $H, W \geq 16$.

### Generator

[Generator architecture](misc/G_architecture.png)

U-Net, 9.37M parameters, 1 input channel ($L$) → 2 output channels ($ab$).

- **Encoder:** four 3×3 conv blocks (Conv → BatchNorm → ReLU) with 64, 128, 256, 512 channels; the first keeps resolution, the next three use stride 2.
- **Bottleneck:** 3×3 conv, stride 2, 512 channels, ReLU (no BatchNorm).
- **Decoder:** four stages of bilinear upsampling → 3×3 conv → BatchNorm → ReLU (512, 256, 128, 64 channels), each concatenated with the matching encoder feature map.
- **Output:** 3×3 conv → 2 channels ($ab$), no activation. The output is concatenated with the input $L$, so lightness passes through unchanged.

**Spatially Independence:** Upsampling resizes each decoder stage to the exact size of its skip connection, and the output is resized to the input size. The generator therefore accepts any $H, W \geq 16$, not just multiples of 16.

### Discriminator

[Discriminator architecture](misc/D_architecture.png)

Convolutional discriminator, 4.32M parameters, input $[L, ab]$ (3 channels).

- Four 5×5 conv layers, stride 2 (64, 128, 256, 512 channels), each with spectral normalization and LeakyReLU(0.2). No BatchNorm.
- A final spectral-normalized 5×5 conv produces a **score map**, which is averaged over $H, W$ into **one score per image**: high for real, low for fake.
- No sigmoid: the score goes straight into the LSGAN objective (0-1 coding: real → 1, fake → 0).

**Spatially Independence:** The convolutions produce a score map whose size follows the input, and averaging it gives one score regardless of $H, W$; there is no fixed-size fully connected layer.

## Training

### Objective

**Discriminator Objective:**
$$
\mathcal{L}_D = \tfrac12\,\mathbb{E}\big[(D(x_{real}) - 1)^2\big] + \tfrac12\,\mathbb{E}\big[D(x_{fake})^2\big]
$$
**Generator Objective:**
$$
\mathcal{L}_G = \tfrac12\,\mathbb{E}\big[(D(x_{fake}) - 1)^2\big] + \lambda_{eff}\,\mathcal{L}_{rec}(\hat{ab}, ab_{rgb})
$$

$\mathcal{L}_{rec}$ is L1 or Huber with threshold $\delta$, computed on the $ab$ channels only. 
For Huber, $\lambda_{eff} = \lambda/\delta$, so large errors get the same gradient as with L1. 
$\delta$ is set in normalized units ($\delta_{Lab}/128$); with $\lambda = 10$ this gives $\lambda_{eff} = 1280, 640, 320$ for $\delta_{Lab} = 1, 2, 4$.

### Setup

Adam (lr = $2\times10^{-4}$, $\beta = (0.5, 0.999)$), batch size 128, one discriminator step per generator step, gradient-norm clipping at 1.0, BF16 autocast, optional `torch.compile`.

Run `python3 src/` from the repository root. Hyper-parameters are set in the `TrainConfig()` called at the bottom of `src/__main__.py`; STL-10 is downloaded to `dataset/` on the first run.

## Metrics

All metrics compare the prediction $[L_{gray}, \hat{ab}]$ with the target $[L_{gray}, ab_{rgb}]$, so they measure chroma error only. 

**Reason for each Metric choice:**

| Metric          | Space  | Reason                                                                                         |
| --------------- | ------ | ---------------------------------------------------------------------------------------------- |
| Lab MAE         | CIELAB | Average color error, in Lab units.                                                             |
| $\Delta E_{76}$ | CIELAB | How far apart predicted and true colors are.                                                   |
| $\Delta E_{00}$ | CIELAB | Perceptual color difference, correcting $\Delta E_{76}$ for lightness, chroma and hue effects. |
| RGB MAE         | sRGB   | Average error of the final image.                                                              |
| PSNR            | sRGB   | Reconstruction quality in dB (higher is better).                                               |
| SSIM            | sRGB   | Catches structural damage (blur, texture loss, artifacts) that pixel errors miss.              |

## Limitations and Further Work
- **Spatial independence is untested.** Both networks accept any input of at least 16×16, but they were trained and evaluated only at 96×96.
- **Scale.** Training on larger and multiple datasets, and how the models behave and scale there.
- **True comparison of L1 Loss and Huber loss.** Test on more $(\lambda, \delta)$ pairs.
