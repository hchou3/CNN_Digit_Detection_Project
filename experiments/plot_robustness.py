import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join("experiments", "results")
CSV_PATH = os.path.join(RESULTS_DIR, "robustness.csv")

PANELS = [
    ("(a) Gaussian noise", "noise sigma", ["noise", "noise_no_denoise"]),
    ("(b) Brightness", "intensity factor", ["brightness"]),
    ("(c) Rotation", "degrees", ["rotation"]),
    ("(d) Scale + position", "photo size in frame", ["scale"]),
]
NAMES = {"noise": "denoised", "noise_no_denoise": "not denoised"}


def load(path):
    results = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            x, y = results.setdefault(row["perturbation"], ([], []))
            x.append(float(row["level"]))
            y.append(100 * float(row["accuracy"]))
    return results


if __name__ == "__main__":
    results = load(CSV_PATH)
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.2))

    for ax, (title, xlabel, kinds) in zip(axes, PANELS):
        for kind in kinds:
            x, y = results[kind]
            ax.plot(x, y, marker="o", label=NAMES.get(kind))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True)

    axes[0].set_ylabel("accuracy (%)", fontsize=8)
    axes[0].legend(fontsize=6, loc="lower left")
    axes[3].invert_xaxis()

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "robustness.png"), dpi=300)
    print("saved robustness.png in", RESULTS_DIR)