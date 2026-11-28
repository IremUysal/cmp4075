# Label Smoothing Reproduction (CMP4509)

Reproduction of **When Does Label Smoothing Help?** (Müller, Kornblith and Hinton, NeurIPS 2019, [arXiv:1906.02629](https://arxiv.org/abs/1906.02629)) for the CMP4509 Introduction to Deep Learning term project.
Group: İrem Uysal, Ilgın Mutluer, Irmak Bulut.

We reproduce two claims for ResNet-56 on CIFAR-100:

- **Experiment 1, representations:** with label smoothing (α = 0.1) the penultimate-layer activations of each class form tighter clusters than without it (α = 0). Paper: Section 2, Figure 1.
- **Experiment 2, calibration:** a network trained with α = 0.05 is about as well calibrated as a baseline after temperature scaling. Paper: Section 3, Table 3, Figure 2.

Knowledge distillation (Section 4 of the paper) is not reproduced.

## Notebooks

| Notebook | What it does | Open |
|---|---|---|
| `CMP4509_LabelSmoothing.ipynb` | Data split, ResNet-56, training of every (α, seed) run, checkpoints | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IremUysal/cmp4075/blob/main/CMP4509_LabelSmoothing.ipynb) |
| `CMP4509_Analysis.ipynb` | No training. Loads the final checkpoints and computes test accuracy, NLL, ECE, temperature scaling, the penultimate-layer projection, cluster tightness and all figures | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IremUysal/cmp4075/blob/main/CMP4509_Analysis.ipynb) |

## How to run

1. Open `CMP4509_LabelSmoothing.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Run all cells from top to bottom. Allow Google Drive access when asked. The notebook creates `MyDrive/CMP4509_LabelSmoothing/` (`data`, `checkpoints`, `results`, `plots`) and downloads CIFAR-100.
3. The last cell trains the runs listed in `RUNS`. By default this is every combination of α ∈ {0, 0.05, 0.1} and seed ∈ {42, 123, 2026} (9 runs).
   To split the work over several sessions or accounts, set only this session's runs, e.g. `RUNS = [(0.1, 42)]`.
4. One run is 64,000 steps, about 1.6 h on a T4. A checkpoint is written every 5,000 steps. If Colab disconnects, run the notebook again: the run resumes from its latest checkpoint. A finished run is loaded, not retrained.
5. Open `CMP4509_Analysis.ipynb` and run all cells. It uses whatever final checkpoints (`..._step64000.pth`) it finds and lists the missing ones.
   If runs were trained on another Google account, share that account's `checkpoints` folder and add its path to `CHECKPOINT_DIRS`.

## Outputs (in your Google Drive)

| File | Content |
|---|---|
| `checkpoints/resnet56_alpha{α}_seed{s}_step{n}.pth` | Model, optimizer and scheduler state |
| `results/history_alpha{α}_seed{s}.json` | Training loss every 1,000 steps; validation loss and accuracy every 4,000 steps |
| `results/metrics_per_run.csv`, `results/metrics_summary.csv` | Test accuracy, NLL, ECE, fitted temperature T, NLL and ECE after temperature scaling; mean ± std per α |
| `results/exp1_tightness_*.csv` | Within-class / between-class distance ratio of the penultimate activations |
| `plots/exp1_penultimate_projection.png` | Experiment 1 figure (beaver, dolphin, otter) |
| `plots/exp2_reliability_diagrams.png` | Experiment 2 reliability diagrams |
| `plots/training_curves.png` | Validation accuracy over training |

## Setup (Appendix A.2 of the paper)

- **Data:** CIFAR-100, training set split 40,000 / 10,000 (fixed permutation, generator seed 42); random crop (padding 4) and horizontal flip; per-channel normalization.
- **Model:** ResNet-56 (3 stages × 9 basic blocks, 16/32/64 channels, 1×1-convolution shortcuts), 861,620 parameters.
- **Training:** SGD with Nesterov momentum 0.9, batch 128, 64,000 steps, learning rate 0.1 divided by 10 at 32,000 and 48,000 steps, weight decay 1e-4, gradient clipping 1.0, loss × 3.
- **Seeds:** 42, 123, 2026 per setting; results are mean ± std over seeds.
- **Calibration:** ECE with 15 bins on the test set; temperature fitted on the validation split.

## Results so far

| Setting | Validation accuracy at 64k steps (3 seeds) | Paper |
|---|---|---|
| α = 0.1 | 68.65 ± 0.28 % | 72.7 ± 0.3 % |
| α = 0 | pending | 72.1 ± 0.3 % |
| α = 0.05 | pending | (ECE 0.024) |

Per-step numbers are in `SONUCLAR.md`; the raw logs are in `results/`. The report source (course LaTeX template) is in `report/`.

## Repository structure

- `CMP4509_LabelSmoothing.ipynb`: training
- `CMP4509_Analysis.ipynb`: evaluation and figures
- `SONUCLAR.md`: results of the finished runs
- `results/history_alpha{α}_seed{s}.json`: raw training logs of the finished runs, copied from Google Drive (the numbers in `SONUCLAR.md` and the report come from these)
- `DEGISIKLIKLER.md`: changes made to the notebooks and why
- `report/`: LaTeX report (`main.tex`, `references.bib`, `figures/`)
- `requirements.txt`

## Reference

Müller, R., Kornblith, S., & Hinton, G. (2019). *When Does Label Smoothing Help?* Advances in Neural Information Processing Systems 32.

## Preliminary Experiment 1 Results

Training and evaluation of the label-smoothed models (α = 0.1) have been completed for three random seeds: 42, 123, and 2026.

| Metric | Mean ± Std |
|---|---|
| Validation accuracy (%) | 68.65 ± 0.28 |
| Test accuracy (%) | 68.41 ± 0.22 |
| Test NLL | 1.352 ± 0.010 |
| Test ECE | 0.019 ± 0.002 |
| Training cluster tightness (2D) | 0.142 ± 0.009 |
| Test cluster tightness (2D) | 0.358 ± 0.006 |

The analysis notebook, CSV results, and preliminary figures are available in this branch.

The comparison with the baseline models (α = 0.0) is pending. Therefore, these results represent preliminary findings rather than a completed reproduction of Experiment 1.
