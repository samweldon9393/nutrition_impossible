"""Section 3.4: simulation of how reliable recovery is in general.

Follows the plan in the Section 3.4 group note:
  1. Ingredient pool: oats, peanuts, sugar, butter, salt, plus the look-alike
     pair (all-purpose and bread flour).
  2. Draw random recipes (random subset of 2-5 ingredients, random amounts),
     compute each exact label, and apply the FDA rounding rules.
  3. Recover each recipe from its label with ordinary least squares (OLS),
     weighted least squares (WLS), and WLS with the no-negative-amounts and
     ingredient-order constraints.
  4. Check the uniform rounding model: compare the actual WLS errors with the
     standard deviations predicted by (A^T W A)^-1.
  5. Main figure: recovery error against condition number.

Run:  venv/bin/python sec3_4.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from util import (AXIS, GRID, INK, INK_2, SERIES, SERIES_2, ingredient_matrix,
                  least_squares, make_label, ordered_least_squares,
                  predicted_std, weighted_cond, weights)

SEED = 2015
N_RECIPES = 500
SUBSET_SIZES = [2, 3, 4, 5]

# Typical largest amount (g per serving) of each ingredient. A recipe uses a
# uniform random amount between 20% and 100% of this, so salt stays a pinch
# and butter stays a minor ingredient, as in real products.
TYPICAL_MAX = {
    "Oats": 40,
    "All-purpose flour": 40,
    "Bread flour": 40,
    "Peanuts": 25,
    "Sugar": 20,
    "Butter": 10,
    "Salt": 0.5,
}
LOOKALIKES = {"All-purpose flour", "Bread flour"}

METHODS = ["OLS", "WLS", "WLS + constraints"]


def random_recipe(rng):
    """Random ingredients and amounts, sorted heaviest first (the order they
    would appear in the ingredient list)."""
    k = rng.choice(SUBSET_SIZES)
    names = list(rng.choice(list(TYPICAL_MAX), size=k, replace=False))
    x = np.array([TYPICAL_MAX[n] * rng.uniform(0.2, 1.0) for n in names])
    order = np.argsort(-x)
    return [names[i] for i in order], x[order]


def recover(names, x_true):
    """Recover one recipe from its rounded label with each method."""
    A = ingredient_matrix(names)
    label = make_label(A, x_true)
    W = weights(label)
    estimates = {
        "OLS": least_squares(A, label),
        "WLS": least_squares(A, label, W),
        "WLS + constraints": ordered_least_squares(A, label, W),
    }
    return {
        "names": names,
        "x_true": x_true,
        "estimates": estimates,
        "rel_error": {m: np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
                      for m, x in estimates.items()},
        "cond": weighted_cond(A, W, normalize=True),
        "std_pred": predicted_std(A, W),
        "lookalike": LOOKALIKES <= set(names),
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarize_methods(results):
    """Median relative error of each method, split by condition number."""
    cond = np.array([r["cond"] for r in results])
    bins = [(0, 10), (10, 100), (100, np.inf)]
    print("\nMedian relative error ||x_hat - x|| / ||x||, by condition number (weighted, columns scaled to length 1)")
    header = f"{'':20s}" + "".join(f"{f'{lo:g}-{hi:g}':>12s}" for lo, hi in bins) + f"{'all':>12s}"
    print(header)
    counts = [np.sum((cond >= lo) & (cond < hi)) for lo, hi in bins] + [len(cond)]
    print(f"{'(recipes)':20s}" + "".join(f"{c:12d}" for c in counts))
    for m in METHODS:
        err = np.array([r["rel_error"][m] for r in results])
        cells = [np.median(err[(cond >= lo) & (cond < hi)]) for lo, hi in bins]
        cells.append(np.median(err))
        print(f"{m:20s}" + "".join(f"{100 * c:11.1f}%" for c in cells))


def check_noise_model(results):
    """If the uniform rounding model is right, each WLS error divided by its
    predicted standard deviation (a z-score) has mean 0 and std 1."""
    print("\nUniform rounding model check (WLS):")
    print(f"{'ingredient':20s}{'n':>6s}{'mean z':>9s}{'std z':>8s}"
          f"{'RMS error (g)':>15s}{'RMS predicted (g)':>19s}")
    rows = {}
    for r in results:
        err = r["estimates"]["WLS"] - r["x_true"]
        for name, e, s in zip(r["names"], err, r["std_pred"]):
            rows.setdefault(name, []).append((e, s))
    all_z = []
    for name in sorted(rows):
        e, s = np.array(rows[name]).T
        z = e / s
        all_z.extend(z)
        print(f"{name:20s}{len(z):6d}{z.mean():9.2f}{z.std():8.2f}"
              f"{np.sqrt(np.mean(e**2)):15.2f}{np.sqrt(np.mean(s**2)):19.2f}")
    all_z = np.array(all_z)
    print(f"{'all':20s}{len(all_z):6d}{all_z.mean():9.2f}{all_z.std():8.2f}")
    print(f"fraction of |z| < 2: {np.mean(np.abs(all_z) < 2):.2f} "
          "(about 0.95 if the model holds)")


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot(results, path):
    cond = np.array([r["cond"] for r in results])
    look = np.array([r["lookalike"] for r in results])
    fig, axes = plt.subplots(1, len(METHODS), figsize=(7.5, 3.0),
                             sharex=True, sharey=True)
    for ax, m in zip(axes, METHODS):
        err = 100 * np.array([r["rel_error"][m] for r in results])
        err = np.maximum(err, 1e-2)  # keep exact recoveries on the log scale
        ax.scatter(cond[~look], err[~look], s=10, color=SERIES, alpha=0.5,
                   linewidths=0, marker="o")
        ax.scatter(cond[look], err[look], s=14, color=SERIES_2, alpha=0.7,
                   linewidths=0, marker="^")

        # Running median, so the trend is readable through the scatter.
        edges = np.logspace(np.log10(cond.min()), np.log10(cond.max()), 12)
        mids, meds = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (cond >= lo) & (cond < hi)
            if inside.sum() >= 5:
                mids.append(np.sqrt(lo * hi))
                meds.append(np.median(err[inside]))
        ax.plot(mids, meds, color=INK, linewidth=2)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(m, fontsize=9, color=INK)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(AXIS)
    axes[0].set_ylabel("Recovery error, % of recipe size", fontsize=8, color=INK_2)
    fig.supxlabel("Condition number (weighted, columns scaled to length 1)",
                  fontsize=8, color=INK_2, y=0.1)

    handles = [
        plt.Line2D([], [], marker="o", color=SERIES, linestyle="none", markersize=5),
        plt.Line2D([], [], marker="^", color=SERIES_2, linestyle="none", markersize=6),
        plt.Line2D([], [], color=INK, linewidth=2),
    ]
    fig.legend(handles, ["Recipe", "Recipe with both flours", "Median"],
               loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(path.with_suffix(ext), dpi=200, bbox_inches="tight")
    print(f"\nsaved {path.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    results = [recover(*random_recipe(rng)) for _ in range(N_RECIPES)]
    print(f"{N_RECIPES} random recipes, seed {SEED}")
    summarize_methods(results)
    check_noise_model(results)
    plot(results, Path("figures/sec3_4_error_vs_condition"))
