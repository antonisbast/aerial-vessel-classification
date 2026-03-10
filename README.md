# Aerial Vessel Image Classification

Portfolio project demonstrating end-to-end machine learning development for maritime image understanding: from dataset creation and model design to evaluation and deployment-ready inference.

## Executive Summary

This project classifies aerial/satellite maritime images into three categories:

- `big_ships`
- `small_ships`
- `no_ships`

Using a small, manually curated dataset and a structured model comparison pipeline (13 total experiments), the best model (**MobileNetV2**) achieved **93.5% test accuracy**.

## Why This Project Matters

Ship detection and classification from overhead imagery is relevant to:

- Maritime traffic monitoring
- Port and logistics intelligence
- Environmental and coastline surveillance

This work focuses on a practical constraint common in real teams: achieving strong performance with limited labeled data.

## Dataset

I built the dataset manually (collection + verification + labeling) and split it into:

| Split | Samples |
|-------|---------|
| Train | 428 |
| Validation | 140 |
| Test | 138 |

**Total:** 706 images

> Note: The dataset is not distributed in this repository. The notebook documents expected class structure and loading workflow so the experiment can be reproduced with equivalent data.

## Methodology

I compared four modeling strategies:

1. **Custom CNNs** (4 architectures with different depth, regularization, and hyperparameters)
2. **Transfer Learning** (VGG16, VGG19, EfficientNetB0, MobileNetV2, ResNet50)
3. **Custom CNN + Data Augmentation**
4. **Transfer Learning + Data Augmentation**

Evaluation was done on a held-out test split, with consistent preprocessing and experiment tracking in the notebook.

## Results

| Model | Test Accuracy |
|-------|---------------|
| MobileNetV2 | **93.5%** |
| MobileNetV2 + Augmentation | 92.8% |
| VGG16 | 91.3% |
| VGG19 | 91.3% |
| VGG16 + Augmentation | 89.9% |
| VGG19 + Augmentation | 88.4% |
| CNN Architecture 2 | 84.1% |
| CNN Architecture 2 + Augmentation | 84.1% |
| CNN Architecture 1 | 81.9% |
| CNN Architecture 4 | 78.3% |
| CNN Architecture 3 | 77.5% |
| ResNet50 | 38.4% |
| EfficientNetB0 | 34.1% |

### Key Findings

- Transfer learning outperformed custom CNNs on limited data
- Model complexity did not guarantee better generalization
- Data augmentation reduced overfitting but did not always improve test accuracy

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- scikit-learn
- Google Colab

## Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

- Open [Bastoulis_Antonis_AIDL02.ipynb](Bastoulis_Antonis_AIDL02.ipynb)
- Configure dataset paths for your environment
- Execute cells in order to reproduce training and evaluation

Recommended reproducibility controls:

- Set fixed random seeds
- Keep stratified splits constant
- Save best checkpoints by validation performance

## Project Structure

```text
.
├── Bastoulis_Antonis_AIDL02.ipynb   # Full pipeline: data loading, training, evaluation
├── requirements.txt                 # Dependencies
└── README.md
```

