# Aerial Vessel Image Classification

An end-to-end deep learning project covering the full ML pipeline -- from manually building a custom dataset to training and evaluating 13 model configurations for classifying aerial images by vessel presence and size.

## Live Demo

Try the model on Hugging Face Spaces: [Aerial Vessel Classifier](https://huggingface.co/spaces/antonisbast/aerial-vessel-classifier)

## The Problem

Identifying and classifying vessels in aerial and satellite imagery is relevant to maritime surveillance, port traffic monitoring, and environmental protection. This project tackles a simplified version of the task: given an aerial image, classify it into one of three categories:

| Class | Description |
|-------|-------------|
| **big_ships** | Cargo ships, tankers, container ships |
| **small_ships** | Boats, yachts, fishing vessels |
| **no_ships** | Ocean, coastline, or maritime scenes without vessels |

## Building the Dataset

Rather than using an existing benchmark, I built the dataset from scratch -- manually collecting aerial vessel images from Google Images, verifying each one, and labeling them into the three classes. The final dataset is intentionally small (706 images), which made the modeling challenge more interesting: how well can deep learning perform with limited data?

| Split | Samples |
|-------|---------|
| Train | 428 |
| Validation | 140 |
| Test | 138 |

The dataset is available on [Google Drive](https://drive.google.com/drive/folders/1QwB7e2NYvRGtCTXpOmj_nZx__fbJZjpO?usp=sharing).

## Approach

I systematically compared four strategies, starting simple and building up:

1. **Custom CNNs** -- 4 architectures with varying depth, kernel sizes, regularization (Dropout, BatchNorm), and hyperparameters to understand what works on this small dataset
2. **Transfer Learning** -- Fine-tuning 5 pretrained models (VGG16, VGG19, EfficientNetB0, MobileNetV2, ResNet50) with frozen ImageNet weights
3. **Data Augmentation + Custom CNN** -- Applying augmentation (rotation, flips, brightness, zoom) to the best custom architecture to combat overfitting
4. **Data Augmentation + Transfer Learning** -- Combining augmentation with the top transfer learning models

## Results

| Model | Test Accuracy |
|-------|--------------|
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

**Best model: MobileNetV2** at 93.5% test accuracy.

## Key Takeaways

- **Transfer learning was the clear winner** -- pretrained models significantly outperformed custom CNNs, even on just 428 training images
- **Simpler architectures beat deeper ones** -- MobileNetV2 and VGG dominated, while ResNet50 and EfficientNetB0 essentially failed (~33%, near random). With limited data, the complex feature hierarchies in deeper networks become a liability rather than an advantage
- **Data augmentation helped regularization, not accuracy** -- augmentation reduced the gap between training and validation accuracy (less overfitting) but didn't consistently boost test performance when the base models already generalized well
- **Dataset size matters more than model complexity** -- the biggest lesson from this project is that a carefully curated small dataset paired with the right pretrained model can deliver strong results without massive compute

## Setup

```bash
pip install -r requirements.txt
```

The notebook is designed to run in **Google Colab**. Mount your Google Drive and update the dataset paths as needed.

## Project Structure

```
.
├── Bastoulis_Antonis_AIDL02.ipynb   # Full experiment notebook
├── requirements.txt                  # Python dependencies
└── README.md
```

## Tech Stack

- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- scikit-learn
- Google Colab
