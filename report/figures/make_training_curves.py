"""Training curves for the report (figures/training_curves.pdf).

Validation accuracy and validation loss every 4,000 steps, mean +/- std over seeds.
Values are copied from results/history_alpha{a}_seed{s}.json (val_step, val_accuracy, val_loss).
Add the alpha = 0 runs to RUNS when they are available.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STEPS = np.arange(4, 65, 4)  # x 1000

RUNS = {
    0.1: {
        "acc": {
            42:   [51.16, 55.67, 59.41, 59.14, 58.00, 61.06, 61.58, 62.13, 68.79, 68.84, 67.88, 67.98, 68.62, 68.71, 68.34, 68.62],
            123:  [49.29, 55.42, 59.02, 57.77, 60.24, 59.19, 60.14, 58.54, 68.31, 68.24, 67.64, 67.70, 68.00, 68.14, 68.11, 68.39],
            2026: [52.57, 57.54, 59.25, 61.61, 60.27, 60.98, 62.17, 60.16, 69.01, 68.90, 68.87, 68.20, 68.72, 68.78, 68.75, 68.95],
        },
        "loss": {
            42:   [1.8287, 1.6714, 1.5719, 1.5872, 1.6410, 1.5464, 1.5390, 1.5146, 1.2857, 1.3080, 1.3430, 1.3615, 1.3449, 1.3476, 1.3555, 1.3580],
            123:  [1.8808, 1.7128, 1.5663, 1.6526, 1.5216, 1.6117, 1.5767, 1.6908, 1.2841, 1.3114, 1.3511, 1.3672, 1.3525, 1.3527, 1.3522, 1.3524],
            2026: [1.7627, 1.5840, 1.5250, 1.4535, 1.5330, 1.5282, 1.4895, 1.5714, 1.2355, 1.2726, 1.3051, 1.3216, 1.3097, 1.3233, 1.3209, 1.3193],
        },
    },
    # 0.0: {"acc": {42: [...], 123: [...], 2026: [...]}, "loss": {...}},   # <- add alpha = 0 here
}
COLORS = {0.0: "#7f7f7f", 0.1: "#1f5bbf", 0.05: "#c46a12"}
PAPER_ACC = {0.0: 72.1, 0.1: 72.7}

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for alpha in sorted(RUNS):
    for ax, key in zip(axes, ("acc", "loss")):
        y = np.array(list(RUNS[alpha][key].values()))
        m, s = y.mean(0), y.std(0, ddof=1)
        ax.plot(STEPS, m, color=COLORS[alpha], lw=1.8, label=fr"$\alpha={alpha}$ (ours, n={len(y)})")
        ax.fill_between(STEPS, m - s, m + s, color=COLORS[alpha], alpha=0.25, lw=0)
    if alpha in PAPER_ACC:
        axes[0].axhline(PAPER_ACC[alpha], color=COLORS[alpha], ls=":", lw=1.2,
                        label=fr"$\alpha={alpha}$, original paper")
for ax in axes:
    for x in (32, 48):
        ax.axvline(x, color="0.6", ls="--", lw=0.8)
    ax.set_xlabel("training step (thousands)")
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("validation accuracy (%)")
axes[0].set_ylim(48, 75)
axes[1].set_ylabel("validation cross-entropy (nats)")
axes[0].legend(fontsize=7.5, frameon=False, loc="lower right")
axes[1].text(32.5, 1.86, "lr 0.1$\\to$0.01", fontsize=7, color="0.4")
axes[1].text(48.5, 1.86, "lr$\\to$0.001", fontsize=7, color="0.4")
fig.tight_layout()
fig.savefig("training_curves.pdf")
fig.savefig("training_curves.png", dpi=200)
print("saved")
