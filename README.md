# Label Smoothing Reproduction (CMP4509)

Reproduction of **When Does Label Smoothing Help?** (Müller, Kornblith and Hinton, NeurIPS 2019, [arXiv:1906.02629](https://arxiv.org/abs/1906.02629)) for the CMP4509 Introduction to Deep Learning term project.

Group: İrem Uysal, Ilgın Mutluer, Irmak Bulut.

We investigate two claims for ResNet-56 on CIFAR-100:

- **Experiment 1, representations:** with label smoothing (α = 0.1), the penultimate-layer activations form tighter class clusters than without label smoothing (α = 0). Paper: Section 2, Figure 1.
- **Experiment 2, calibration:** label smoothing (α = 0.05) improves model calibration and can reduce the need for post-hoc temperature scaling. Paper: Section 3, Table 3, Figure 2.

Knowledge distillation (Section 4 of the paper) is not reproduced.

## Notebooks

| Notebook | What it does | Open |
|---|---|---|
| `CMP4509_Experiment1_Training.ipynb` | Data preparation, ResNet-56 implementation, model training and checkpoint management. Supports all alpha and seed combinations. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IremUysal/cmp4075/blob/ilgin-duzeltmeler/CMP4509_Experiment1_Training.ipynb) |
| `CMP4509_Analysis.ipynb` | Loads all nine final checkpoints and computes test accuracy, NLL, ECE, temperature scaling, penultimate-layer projections, cluster tightness and experimental figures. No model retraining. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IremUysal/cmp4075/blob/ilgin-duzeltmeler/CMP4509_Analysis.ipynb) |

## How to run

1. Open `CMP4509_Experiment1_Training.ipynb` in Colab and choose **Runtime → Change runtime type → GPU**.
2. Run the cells from top to bottom. Allow Google Drive access when asked. The notebook creates `MyDrive/CMP4509_LabelSmoothing/` and downloads CIFAR-100.
3. The last cell trains the runs listed in `RUNS`. By default, this includes every combination of α ∈ {0.0, 0.05, 0.1} and seed ∈ {42, 123, 2026}, for a total of nine runs.

   To reproduce only the label-smoothed models for Experiment 1, use:

   `RUNS = [(0.1, 42), (0.1, 123), (0.1, 2026)]`

4. One run consists of 64,000 training steps and takes approximately 1.6 hours on a T4 GPU in our training environment. Checkpoints are saved every 5,000 steps and at the final training step. If Colab disconnects, training can resume from the latest checkpoint. Completed runs are loaded without retraining.
5. Open `CMP4509_Analysis.ipynb`. Make all nine final checkpoints available and configure `CHECKPOINT_DIRS` if necessary.
6. Run the analysis notebook from top to bottom to reproduce the evaluation metrics and experimental figures.

The analysis notebook requires all nine final checkpoints. Checkpoints trained on different Google accounts must be copied or shared before running the analysis.

## Google Drive directories

The final analysis uses the following checkpoint directories:

| Directory | Content |
|---|---|
| `checkpoints_baseline/` | Baseline models (α = 0.0) |
| `checkpoints_exp2_clean/` | Experiment 2 models (α = 0.05) |
| `checkpoints/` | Experiment 1 models (α = 0.1) |
| `results_final/` | Final evaluation CSV files |
| `plots_final/` | Final experimental figures |

All directories are located under `MyDrive/CMP4509_LabelSmoothing/`.

Checkpoint files follow the naming convention `resnet56_alpha{α}_seed{s}_step64000.pth`.

## Outputs

The final experimental results and figures are available in this repository.

| File | Content |
|---|---|
| `results/history_alpha*_seed*.json` | Training histories for all nine model runs |
| `results/metrics_per_run.csv` | Test accuracy, NLL, ECE and temperature scaling metrics for each run |
| `results/metrics_summary.csv` | Mean and standard deviation of evaluation metrics |
| `results/exp1_tightness_per_run.csv` | Cluster tightness measurements for each run |
| `results/exp1_tightness_summary.csv` | Aggregated cluster tightness measurements |
| `results/plots/exp1_penultimate_projection.png` | Experiment 1 figure: beaver, dolphin and otter representations |
| `results/plots/exp2_reliability_diagrams.png` | Experiment 2 reliability diagrams |
| `results/plots/training_curves.png` | Validation accuracy over training |

## Setup (Appendix A.2 of the paper)

- **Data:** CIFAR-100. The experimental protocol uses 40,000 training samples, 10,000 validation samples and 10,000 test samples. The training-validation split uses a fixed permutation with generator seed 42.
- **Data augmentation:** Random crop (padding 4), horizontal flip and per-channel normalization.
- **Model:** ResNet-56 (3 stages × 9 basic blocks, 16/32/64 channels, 1×1-convolution shortcuts), 861,620 parameters.
- **Training:** SGD with Nesterov momentum 0.9, batch size 128, 64,000 steps, learning rate 0.1 divided by 10 at steps 32,000 and 48,000, weight decay 1e-4, gradient clipping 1.0 and loss multiplier 3.
- **Label smoothing:** α = 0.0, 0.05 and 0.1.
- **Seeds:** 42, 123 and 2026 per setting. Results are reported as mean ± sample standard deviation.
- **Calibration:** ECE with 15 bins on the test set. Temperature is fitted on the validation split by minimizing NLL.

## Final Results

Training and evaluation have been completed for all nine model runs.

### Classification and Calibration Results

| Setting | Test Accuracy (%) | Test NLL | Test ECE |
|---|---:|---:|---:|
| α = 0.0 | 67.85 ± 0.21 | 1.819 ± 0.036 | 0.200 ± 0.002 |
| α = 0.05 | 67.92 ± 0.36 | 1.348 ± 0.023 | 0.049 ± 0.004 |
| α = 0.1 | 68.41 ± 0.22 | 1.352 ± 0.010 | 0.019 ± 0.002 |

Label smoothing with α = 0.1 achieves the highest mean test accuracy and the lowest ECE before temperature scaling.

### Experiment 1 — Penultimate-Layer Representations

Cluster tightness is measured as the ratio of mean within-class distance to mean between-class centroid distance. Lower values indicate more compact clusters relative to their separation.

The following results are calculated for the selected classes: beaver, dolphin and otter.

| Setting | Training 64D | Training 2D | Test 64D | Test 2D |
|---|---:|---:|---:|---:|
| α = 0.0 | 0.882 ± 0.036 | 0.186 ± 0.007 | 1.222 ± 0.047 | 0.347 ± 0.016 |
| α = 0.05 | 0.744 ± 0.022 | 0.162 ± 0.013 | 1.252 ± 0.017 | 0.386 ± 0.012 |
| α = 0.1 | 0.603 ± 0.043 | 0.142 ± 0.009 | 1.120 ± 0.034 | 0.358 ± 0.006 |

Compared with the baseline, α = 0.1 reduces the training cluster tightness ratio by approximately 31.6% in the original 64-dimensional feature space and 23.7% in the two-dimensional projection.

The results qualitatively support the original paper's finding that label smoothing encourages more compact training representations. However, the improvements are less consistent on unseen test samples.

![Experiment 1 — Penultimate-layer representations](results/plots/exp1_penultimate_projection.png)

### Experiment 2 — Implicit Model Calibration

| Setting | Temperature | ECE Before Scaling | ECE After Scaling |
|---|---:|---:|---:|
| α = 0.0 | 2.301 ± 0.010 | 0.200 ± 0.002 | 0.0161 ± 0.0005 |
| α = 0.05 | 1.056 ± 0.007 | 0.049 ± 0.004 | 0.0262 ± 0.0057 |
| α = 0.1 | 0.934 ± 0.011 | 0.019 ± 0.002 | 0.0362 ± 0.0004 |

Label smoothing substantially improves calibration before temperature scaling. The α = 0.05 setting reduces unscaled ECE by approximately 75.6% compared with the baseline.

Temperature scaling is particularly effective for the baseline model, which achieves the lowest ECE after calibration.

These findings qualitatively support the calibration benefits reported in the original paper, although the numerical results differ.

![Experiment 2 — Reliability diagrams](results/plots/exp2_reliability_diagrams.png)

### Training Curves

Validation accuracy improves substantially following the learning rate reduction at step 32,000 and becomes more stable after the second reduction at step 48,000.

![Training curves](results/plots/training_curves.png)

Detailed experimental results are available in `SONUCLAR.md`. The raw training histories and evaluation metrics are stored in `results/`.

## Repository Structure

- `CMP4509_Experiment1_Training.ipynb`: Model implementation and training.
- `CMP4509_Analysis.ipynb`: Shared evaluation, calibration and visualization.
- `SONUCLAR.md`: Experimental results and comparisons.
- `DEGISIKLIKLER.md`: Changes made to the notebooks and their explanations.
- `results/`: Training histories and final evaluation CSV files.
- `results/plots/`: Final experimental figures.
- `report/`: LaTeX report source (`main.tex`, `references.bib`, `figures/`).
- `requirements.txt`: Python dependencies.

## Limitations

This reproduction focuses on selected experiments using CIFAR-100 and ResNet-56. Results are based on three random seeds per setting and represent a qualitative rather than an exact numerical replication of the original paper.

The training-data provenance of the final baseline checkpoints requires confirmation to ensure that all models followed the same training-validation split.

Knowledge distillation is outside the scope of this project.

## Reference

Müller, R., Kornblith, S., & Hinton, G. (2019). *When Does Label Smoothing Help?* Advances in Neural Information Processing Systems, 32.
