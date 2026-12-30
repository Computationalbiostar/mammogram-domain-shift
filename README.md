# How many local scans does a breast-lesion AI need at a new hospital?

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white) ![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)

A segmentation model trained on US mammograms loses about half its accuracy on scans from an Indian hospital. This project measures how much of that loss comes back when the model is fine-tuned on 10, 25, 50, 100 or 171 local images, and at what cost in false alarms.

**Research use only. This is not a diagnostic tool.**

![Main result](figures/figure_main.png)

*Left: overlap with the radiologist's outline (Dice). Right: share of normal scans on which the model marks something. Bars are 95% confidence intervals.*

| | US test set | Indian scans, unchanged | After 50 outlined + 50 normal local scans |
|---|---|---|---|
| **Dice** | 0.58 | 0.27 | **0.56** |
| **False alarms on normal scans** | not measured | 49% | **31%** |

## Main findings

1. **The model does not transfer.** Dice falls from 0.58 on US test images to 0.27 on Indian ones.
2. **A small amount of local data recovers most of the loss.** Ten outlined images raise Dice to 0.53. Fifty outlined images plus fifty normal scans raise it to 0.56, which is 94% of the drop (95% CI 63% to 133%).
3. **Outlines matter.** Letting the model see local scans without outlines recovers only about a third of the drop.
4. **Normal scans keep false alarms down.** With 50 images, adding normal scans lowers the false-alarm rate by 30 percentage points (19 to 43) compared with fine-tuning on lesion images alone. They need no outlining.
5. **US pre-training showed no clear benefit here.** Training on the local images alone gave similar Dice at every size.
6. **Attention gates made no measurable difference.**
7. **DMID contains duplicate scans.** I found 11 pairs, three of them split between the test set and the rest of the data. Random splits of this dataset can leak. The list is in [`results/duplicate_pairs.csv`](results/duplicate_pairs.csv).

## Results on the cleaned DMID test set

47 lesion images and 37 normal scans. Values are means over 5 repeats (3 for "DMID only"), with 95% confidence intervals.

| Method | Local lesion images | Dice | Drop recovered | False alarms on normal scans |
|---|---|---|---|---|
| Unchanged US model | 0 | 0.27 (0.19 to 0.35) | | 49% (32 to 67) |
| No outlines | 171 | 0.38 (0.28 to 0.46) | 34% | 56% (41 to 70) |
| All layers | 10 | 0.53 (0.42 to 0.63) | 84% | 57% (39 to 74) |
| All layers | 171 | 0.62 (0.51 to 0.71) | 112% | 62% (48 to 77) |
| All layers + normals | 10 | 0.49 (0.38 to 0.60) | 72% | 32% (19 to 47) |
| **All layers + normals** | **50** | **0.56 (0.46 to 0.66)** | **94%** | **31% (18 to 46)** |
| All layers + normals | 171 | 0.62 (0.51 to 0.71) | 112% | 34% (20 to 50) |
| Few layers | 171 | 0.59 (0.49 to 0.68) | 103% | 77% (65 to 88) |
| DMID only (no US training) | 171 | 0.64 (0.53 to 0.73) | 117% | 34% (19 to 52) |
| Attention U-Net | 171 | 0.62 (0.51 to 0.72) | 127% | 59% (44 to 75) |

- **Dice**: overlap between the model's outline and the radiologist's, from 0 (none) to 1 (perfect).
- **Drop recovered**: gain in Dice as a share of the drop from the US test set to DMID, for the same network. The Attention U-Net has its own US score (0.55), so its percentage is not directly comparable with the U-Net's.
- The fall in false alarms from the unchanged model to "All layers + normals" is not statistically clear (with 50 images: -17 points, 95% CI -36 to +2).

The full table is in [`results/final_results.csv`](results/final_results.csv), and direct comparisons between methods are in [`results/comparisons.csv`](results/comparisons.csv).

## Before and after

![Before and after fine-tuning](figures/before_after.png)

*Orange: radiologist. Blue dashed: unchanged model. Green: after fine-tuning on all local images with normal scans. The scans were picked by rule and include the worst case: IMG320, top right, was found before and is missed now.*

## Data

| | CBIS-DDSM | DMID |
|---|---|---|
| Country | United States | India |
| Type | Scanned film | Digital |
| Used here | 1,592 images with masses, 892 patients | 510 images |
| Role | Training the starting model | Fine-tuning and testing |

The images are not included in this repository. Download them from the original sources listed below.

## Method

```mermaid
flowchart LR
    A[US mammograms<br>CBIS-DDSM] --> B[Train U-Net]
    B --> C[Test unchanged<br>on Indian scans]
    D[Indian mammograms<br>DMID] --> E[Clean and split<br>by blocks]
    E --> C
    C --> F[Fine-tune on 10 to 171<br>local images, 140 runs]
    E --> F
    F --> G[Remove duplicates<br>and recalculate]
```

- **Model:** U-Net with an ImageNet-pretrained ResNet-34 encoder, 768 x 768 input, Dice plus cross-entropy loss.
- **Preprocessing:** breast cropping, one common orientation, removal of white film edges, and brightness scaling from the breast alone.
- **Splits:** CBIS-DDSM by patient. DMID has no patient IDs, but neighbouring image numbers tend to belong together, so it is split into blocks of consecutive numbers with a gap between them.
- **Fine-tuning:** training length and learning rates were fixed in advance for each number of images. No extra outlined DMID images were used to stop training or choose settings.
- **Cut-off:** chosen once on US validation images, then frozen.
- **Uncertainty:** 4,000 bootstrap samples over patients and training repeats together.
- **Duplicates:** all 510 DMID scans were compared by tissue texture. Three copied test scans and ten scans within three image numbers of them were removed from the test set.

![Duplicate scans](figures/closest_pairs.png)

*The first two pairs are the same scan stored under two numbers. The other four are different scans.*

## Limitations

- One hospital and a small test set, so the intervals are wide.
- DMID lesions are larger than CBIS-DDSM lesions (median 1.6% against 0.28% of the image) and easier to find: a rule that marks the brightest spot, with no learning, reaches Dice 0.36 on DMID and 0.15 on CBIS-DDSM. Recovering 100% of the drop therefore means the same score, not equal skill on an equally hard task.
- The two datasets differ in film against digital imaging, in lesion types and in who drew the outlines. The drop cannot be put down to the patient population.
- About 47% of the cleaned DMID lesion images include calcifications, which the US model was not trained on. Without them the pattern is the same: Dice 0.34 unchanged and 0.58 with 50 images plus normals.
- Without patient IDs, two views of one patient could still sit on both sides of the split.
- Eight duplicate pairs lie within the DMID training images, so the 171 images are about 163 different scans.
- The "normals" and "no outlines" methods were added after seeing early test scores of the unchanged model and of a short trial run. The test set was cleaned after the first full results, using a rule fixed before the cleaned scores were calculated.
- Each network was trained on CBIS-DDSM once, so a small difference between the two networks could be chance.

## Repository

| Path | Contents |
|---|---|
| [`notebooks/01_data_prep.ipynb`](notebooks/01_data_prep.ipynb) | Cleans DMID, matches images to masks, makes the splits |
| [`notebooks/02_baseline.ipynb`](notebooks/02_baseline.ipynb) | Trains on CBIS-DDSM and tests unchanged on DMID |
| [`notebooks/03_finetune.ipynb`](notebooks/03_finetune.ipynb) | 140 fine-tuning runs on two GPUs |
| [`notebooks/04_checks.ipynb`](notebooks/04_checks.ipynb) | Finds duplicates, tests how easy the data is, makes the final tables and figures |
| [`results/`](results) | Final results as CSV files |
| [`figures/`](figures) | Figures used on this page |

## How to run it

The notebooks are written for [Kaggle](https://www.kaggle.com), which hosts both datasets.

| Step | Notebook | Attach as input | Accelerator |
|---|---|---|---|
| 1 | `01_data_prep` | *DMID Breast Cancer Mammography Dataset* (orvile) | None |
| 2 | `02_baseline` | Output of 01, *CBIS-DDSM: Breast Cancer Image Dataset* (awsaf49) | GPU, Internet on |
| 3 | `03_finetune` | Outputs of 01 and 02 | GPU T4 x2, Internet on |
| 4 | `04_checks` | Outputs of 01, 02 and 03 | None |

Use **Save & Run All (Commit)** for each step, so that its output can be attached to the next. Notebook 03 took about 4 hours.

## Related work

- A 2026 study tested models on DMID without retraining and reported a similar loss of accuracy ([arXiv:2604.23899](https://arxiv.org/abs/2604.23899)).
- Earlier work fine-tuned mammogram classifiers for new datasets ([arXiv:1708.09427](https://arxiv.org/abs/1708.09427), [arXiv:2508.15452](https://arxiv.org/abs/2508.15452)).

## Data sources and image credits

The figures and notebook outputs show scans from both datasets, cropped, resized and brightness-adjusted, with outlines added. CBIS-DDSM is shared under CC BY 3.0. The Kaggle copy of DMID lists both CC BY 4.0 and CC BY-SA 4.0, so the DMID pictures here are shared under CC BY-SA 4.0. Please cite the original authors if you reuse them.

- Lee et al. (2017), CBIS-DDSM. [doi:10.1038/sdata.2017.177](https://doi.org/10.1038/sdata.2017.177)
- Oza et al. (2023), DMID. [doi:10.6084/m9.figshare.24522883.v2](https://doi.org/10.6084/m9.figshare.24522883.v2)
- Oktay et al. (2018), Attention U-Net. [arXiv:1804.03999](https://arxiv.org/abs/1804.03999)

## License

Copyright (c) 2026 Computationalbiostar. The code is released under the [MIT License](LICENSE). The mammograms shown in the figures and notebooks are not covered by it: they keep the licences of their original datasets, listed under [Data sources and image credits](#data-sources-and-image-credits).
