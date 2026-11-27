# Label Smoothing Reproduction
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IremUysal/cmp4075/blob/main/CMP4509_LabelSmoothing.ipynb)

## How to Run the Notebook

1. Open the notebook using the **Open in Colab** button above.
2. Sign in to your Google account.
3. In Google Colab, select **Runtime → Change runtime type** and choose a GPU runtime if available.
4. Run the notebook cells from top to bottom.
5. When prompted, authorize Google Drive access.
6. The project directories will be created automatically in your own Google Drive.
7. CIFAR-100 will be downloaded automatically if it is not already available.
8. Run the experiment cells to train the models and generate the metrics and figures.

**Note:** Training checkpoints and experiment outputs are stored in the user's own Google Drive. Anyone runs the notebook using their own Google account and runtime.

## Overview

This project reproduces selected experiments from the paper:

**When Does Label Smoothing Help?**  
Müller, Kornblith, and Hinton (2019).

The project investigates the effects of label smoothing on neural network representations and model calibration using CIFAR-100 and ResNet-56.

## Research Experiments

### Experiment 1: Penultimate Layer Representations
- Compare a baseline model (α = 0.0) with a label-smoothed model (α = 0.1).
- Investigate the learned representations in the penultimate layer.
- Focus on selected CIFAR-100 classes, including beaver, dolphin, and otter.

### Experiment 2: Implicit Model Calibration
- Compare baseline training (α = 0.0) with label smoothing (α = 0.05).
- Evaluate calibration using Expected Calibration Error (ECE).
- Generate reliability diagrams using 15 bins.

## Dataset

- CIFAR-100
- 40,000 training samples
- 10,000 validation samples

The original CIFAR-100 training data is split into training and validation subsets.

## Model

- ResNet-56
- PyTorch

## Training Configuration

- Batch size: 128
- Training steps: 64,000
- Optimizer: SGD with Nesterov momentum
- Momentum: 0.9
- Initial learning rate: 0.1
- Weight decay: 0.0001
- Gradient clipping: 1.0
- Loss multiplier: 3
- Learning rate decay at steps 32,000 and 48,000
- Data augmentation: Random Crop and Horizontal Flip

## How to Run

1. Open the notebook in Google Colab.
2. Select a GPU runtime.
3. Run the notebook cells from top to bottom.
4. Follow the notebook instructions to train the models and generate the results.

The notebook is designed to run on Google Colab with a GPU runtime.

## Repository Structure

- `CMP4509_LabelSmoothing.ipynb` — notebook containing dataset preparation, model implementation, training, evaluation, and experiment analysis.

## Reproducibility

Experiments use fixed random seeds to support reproducibility.

The notebook includes model training, evaluation, and the generation of figures and metrics used in the project report.

## Limitations

This reproduction focuses on selected experiments from the original paper. The Knowledge Distillation experiment is not included.

## Reference

Müller, R., Kornblith, S., & Hinton, G. (2019). *When Does Label Smoothing Help?* NeurIPS.
