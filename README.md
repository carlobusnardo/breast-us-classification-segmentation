# Breast Ultrasound Lesion Classification & Segmentation

Deep learning pipeline for **computer-aided diagnosis on breast ultrasound (US) images**: three-class classification (Normal / Benign / Malignant), lesion segmentation, and Benign-vs-Malignant classification on segmented lesions. Two complementary workflows are built and compared.

> Course project — *Applied AI in Biomedicine*, MSc Biomedical Engineering, Politecnico di Milano (A.Y. 2025/26).
> Authors: **Carlo Busnardo**, Emanuele Nocera, Fabio Villa.

---

## Goal

Breast cancer is the most frequently diagnosed cancer among women worldwide. Ultrasound is increasingly accessible and widely used for breast evaluation, but it is strongly operator-dependent: images are low-contrast and speckle-affected, and how visible the key findings are depends on breast anatomy and tumour characteristics.

The assignment was to build models that, given a breast US image and its ground-truth lesion mask for training, solve **two pipelines with four tasks**:

| Pipeline | Task | Model required |
|---|---|---|
| **1 — Classification → Segmentation** | **1a.** Classify each image as Normal / Benign / Malignant | 3-class classification model |
| | **1b.** Segment the lesions of Benign and Malignant images | 2-class (lesion / background) segmentation model |
| **2 — Segmentation → Classification** | **2a.** Segment the lesions on all images (N / B / M) | segmentation model on the full dataset |
| | **2b.** Classify Benign vs Malignant using the **masked** image | 2-class classification model |

Requirements included evaluating every task with appropriate metrics (confusion matrices for classification), justifying every design choice, and **comparing the two approaches** both methodologically and in terms of results.

**Dataset (as provided):** 1,531 images from 968 patients (460 Normal, 706 Benign, 365 Malignant), each with a binary lesion mask (`<id>.png` / `<id>_mask.png`) and labels in a metadata sheet (`0 = Benign, 1 = Malignant, 2 = Normal`). A patient can have several images, and an image can contain several lesions. After checking image–mask pairs, **1,503 valid pairs** were used.

**Deliverables:** a paper-style report, training code and final models, and, after submission, predictions on an **unlabelled external test set** in the same format as the training labels. `05_inference_test_set.ipynb` produces those predictions for both pipelines.

---

## Results (internal held-out test set, patient-level split)

| Task | Model | Main result |
|---|---|---|
| **1a** — 3-class classification | VGG16, 5-fold ensemble + TTA | **Accuracy 0.793 · macro F1 0.791 · macro AUC 0.926** (Malignant AUC 0.955) |
| **1b** — B/M lesion segmentation | U-Net (VGG16 encoder), 3-seed ensemble + post-processing | **Dice 0.755 ± 0.283 · IoU 0.669** |
| **2a** — segmentation incl. Normal | U-Net (VGG16 encoder), Dice-weighted 3-seed ensemble + post-processing | **Dice B+M 0.706 · global Dice 0.669 · image-level lesion sensitivity 92.2 %**, specificity 56.8 % |
| **2b** — B vs M on masked images | VGG16, 5-fold ensemble | **Accuracy 0.876 · AUC 0.937 · sensitivity 85.4 % · specificity 88.7 %** |

<details>
<summary>Detailed tables</summary>

**Task 1a — ensemble on 242 test images**

| Metric | Standard | TTA |
|---|---|---|
| Accuracy | 0.789 | **0.793** |
| Precision (macro) | 0.793 | 0.793 |
| Recall (macro) | 0.782 | 0.790 |
| F1 (macro) | 0.783 | 0.791 |
| AUC (macro) | 0.919 | **0.926** |

5-fold CV: validation accuracy 0.748 ± 0.017. Ensemble vs. mean single model: +4.0 % accuracy, +2.2 % AUC.

**Task 2a — post-processing threshold sweep (min connected-component area)**

| min_area (px) | Dice B+M | False-alarm rate on Normal | Global Dice |
|---|---|---|---|
| 0 | 0.715 | 50.6 % | 0.653 |
| 100 | 0.715 | 49.4 % | 0.657 |
| **200 (selected)** | **0.706** | **43.2 %** | **0.669** |
| 500 | 0.588 | 29.6 % | 0.626 |
| 1000 | 0.459 | 16.0 % | 0.562 |

Contribution of each inference stage to the global Dice: uniform ensemble 0.487 → Dice-weighted ensemble 0.653 (+0.166) → + post-processing 0.669 (+0.016).

**Task 2b — ensemble on 145 test images**

| Metric | Standard | TTA |
|---|---|---|
| Accuracy | **0.876** | 0.862 |
| Sensitivity | **0.854** | 0.833 |
| Specificity | **0.887** | 0.876 |
| F1 | **0.863** | 0.847 |
| AUC | 0.937 | 0.936 |

5-fold CV: validation accuracy 0.910 ± 0.018. TTA did not help on masked inputs and was not used in the final model.

</details>

### Figures

| | |
|---|---|
| ![Task 1a confusion matrix](docs/figures/task1a_confusion_matrix.png) | ![Task 2b confusion matrix](docs/figures/task2b_confusion_matrix.png) |
| *Task 1a — confusion matrix, TTA ensemble (counts and row-normalised)* | *Task 2b — confusion matrix, B vs M ensemble* |
| ![Task 2a Dice distribution](docs/figures/task2a_dice_distribution.png) | ![Task 2a lesion detection](docs/figures/task2a_lesion_detection_cm.png) |
| *Task 2a — Dice distribution: bimodal because of Normal images (all-or-nothing Dice on empty masks)* | *Task 2a — image-level lesion detection (TP 166, FP 35, FN 14, TN 46)* |

No ultrasound images are included in this repository; see [Data](#data).

---

## Methods

### Data and splitting
- **1,503 breast US images from 968 patients** (Benign 45.2 %, Normal 30.6 %, Malignant 24.2 %), each with a ground-truth lesion mask.
- **Patient-level, stratified splitting** in every task (all images of a patient in one subset only) to avoid data leakage; leakage is checked explicitly in the code.

### Preprocessing (shared by all tasks)
Grayscale conversion → **CLAHE** (clip 2.0, 8×8 tiles) → aspect-preserving resize to **224×224 with zero padding** (nearest-neighbour for masks).
- Classification input: grayscale replicated to 3 channels + ImageNet normalisation.
- Segmentation input: single-channel grayscale.

### Classification (Tasks 1a, 2b)
- **VGG16** pretrained on ImageNet, partial fine-tuning (early blocks frozen), GAP → Dense(512, ReLU) → Dropout(0.5) → softmax (3 classes) / sigmoid (binary).
- **Focal loss** (γ = 2, α = 0.25) + **balanced class weights** for class imbalance (Malignant up-weighted ≈ 1.8×).
- Geometric on-the-fly augmentation (rotation, shift, zoom, shear, horizontal flip; no vertical flip, to keep US orientation).
- **Patient-level stratified 5-fold CV** → 5 models combined by **soft voting**; **Test-Time Augmentation** (10 augmented views + original) evaluated.
- Task 2b input = image × lesion mask, so that the classifier only sees the lesion.

### Segmentation (Tasks 1b, 2a)
- **U-Net with VGG16 encoder** (ImageNet weights, fully trainable), bilinear upsampling, BatchNorm + Dropout(0.3), 2-channel softmax output.
- **Loss: 0.2·BCE + 0.8·(1 − Dice)** computed on the lesion channel only.
- Image–mask-coupled augmentation (incl. vertical flip), alignment verified visually.
- **Ensemble of 3 models** (seeds 44 / 123 / 456) combined by a **validation-Dice-weighted average**.
- **Post-processing:** removal of connected components below a minimum area (50 px for 1b, 200 px for 2a, chosen by threshold sweep) + 3×3 morphological closing.
- Task 2a: custom Keras callback (`PerGroupDiceCallback`) tracking **Dice on B+M images** and **false-alarm rate on Normal images** separately at every epoch, since a single Dice is misleading when empty masks are included.

### Workflow comparison (key takeaways)
- **Workflow 1** gives better segmentation on images that contain a lesion (Dice 0.755 vs 0.706) and a fast 3-class triage, but Task 1a errors propagate to the choice of which images get segmented.
- **Workflow 2** handles unlabelled images end-to-end and reaches 92 % image-level lesion sensitivity, at the cost of false alarms on Normal images (specificity 57 %).
- Lesion appearance alone (masked input) separates Benign from Malignant with AUC 0.937; note that Task 2b was trained and evaluated on **ground-truth** masks, so in a fully automated pipeline errors from Task 2a would propagate.

---

## Repository structure

```
.
├── notebooks/
│   ├── 00_preprocessing.ipynb            # CLAHE, padding/resize, builds preprocessed_dataset.npz
│   ├── 01_task1a_classification.ipynb    # VGG16 3-class, 5-fold CV, TTA, ensemble
│   ├── 02_task1b_segmentation.ipynb      # U-Net B/M segmentation, 3-seed ensemble, post-processing
│   ├── 03_task2a_segmentation.ipynb      # U-Net on full dataset, per-group Dice / FAR, threshold sweep
│   ├── 04_task2b_classification.ipynb    # VGG16 binary on masked images, 5-fold CV
│   └── 05_inference_test_set.ipynb       # runs both pipelines on the unlabelled test set
├── docs/figures/                         # result plots (statistics only)
├── requirements.txt
└── README.md
```

Notebook outputs have been cleared on purpose (see [Data](#data)).

## How to run

The notebooks were developed on **Google Colab (GPU)** with data and model weights on Google Drive.

1. Get access to the dataset (not distributed here) and place the zip on Drive.
2. Run `00_preprocessing.ipynb` to create `preprocessed_dataset.npz`.
3. Set `BASE_DIR` / `DATA_PATH` at the top of each task notebook and run notebooks `01`–`04`.
4. For new images, fill in the paths in the **CONFIG / PATHS** cell of `05_inference_test_set.ipynb` and run it. It writes PNG masks and an `.xlsx` with the predicted labels for each pipeline.

> Note on `03_task2a_segmentation.ipynb`: the Colab session crashed while training the third ensemble model, so its training history was not saved. The model weights (best epoch) were saved and are used for all reported results. For that model the notebook rebuilds an **approximate (synthetic) history**, clearly flagged in the code: it is used for the training-curve plot, and it is rescaled so that its maximum equals the real best validation Dice read from the training log, which is the only value used for the ensemble weighting.

## Data

The dataset (breast US images and lesion masks) was provided for the course and is **not included** in this repository. To avoid redistributing medical images, the notebooks contain no outputs and the repository contains no ultrasound images — only aggregate results and statistical plots.

## Tech stack

Python · TensorFlow / Keras · NumPy · pandas · OpenCV · scikit-image · scikit-learn · Matplotlib · Seaborn · Google Colab

## References

1. Al-Dhabyani W. et al., *Dataset of breast ultrasound images*, Data in Brief, 2020.
2. Simonyan K., Zisserman A., *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR, 2015.
3. Ronneberger O. et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI, 2015.
4. Lin T.-Y. et al., *Focal Loss for Dense Object Detection*, ICCV, 2017.
5. Taghanaki S.A. et al., *Combo loss: Handling input and output imbalance in multi-organ segmentation*, CMIG, 2019.
6. Lakshminarayanan B. et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS, 2017.
