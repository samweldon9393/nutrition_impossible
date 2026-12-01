"""Section 3.2: look-alike ingredients (all-purpose vs. bread flour).

Builds the figure suggested in the Section 3.2 group note: for each ingredient,
the range of amounts consistent with the rounded label, drawn as a shaded
interval, comparing the flour blend against the peanut example from 3.1.

It also re-computes the numbers quoted in the 3.2 text and prints them next to
the values in the draft, so we can check them.

Run:  venv/bin/python sec3_2.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from util import (AXIS, GRID, INK, INK_2, NUTRIENTS, SERIES, feasible_range,
                  ingredient_matrix, least_squares, make_label, predicted_std,
                  weighted_cond, weights)


def analyze(name, ingredients, recipe):
    A = ingredient_matrix(ingredients)
    x_true = np.array(recipe, dtype=float)
    label = make_label(A, x_true)
    W = weights(label)
    x_wls = least_squares(A, label, W)
    std = predicted_std(A, W)
    ranges = [feasible_range(A, label, np.eye(len(ingredients))[j])
              for j in range(len(ingredients))]
    total = feasible_range(A, label, np.ones(len(ingredients)))
    a, b = A.T
    return {
        "name": name,
        "ingredients": ingredients,
        "serving": x_true.sum(),
        "label": label,
        "x_true": x_true,
        "x_wls": x_wls,
        "std": std,
        "ranges": ranges,
        "total": total,
        "cosine": a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
        "cond_weighted": weighted_cond(A, W),
    }


def report(r, draft):
    print(f"\n=== {r['name']} ({r['serving']:.0f} g serving) ===")
    print("label: " + ", ".join(f"{n} {v:g}" for n, v in zip(NUTRIENTS, r["label"])))
    print(f"cosine similarity of columns: {r['cosine']:.5f}")
    print(f"weighted condition number:    {r['cond_weighted']:.1f}")
    print(f"possible total amount:        {r['total'][0]:.1f} to {r['total'][1]:.1f} g")
    for ing, xt, xw, sd, (lo, hi) in zip(r["ingredients"], r["x_true"], r["x_wls"],
                                         r["std"], r["ranges"]):
        print(f"  {ing:18s} true {xt:5.2f}  WLS {xw:5.2f} +/- {sd:4.1f}  "
              f"possible {lo:5.1f} to {hi:5.1f} g")
    if draft:
        print("draft says: " + "; ".join(draft))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot(results, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    rows, labels = [], []
    y = 0
    for r in results:
        for j, ing in enumerate(r["ingredients"]):
            pct = 100 / r["serving"]
            lo, hi = (v * pct for v in r["ranges"][j])
            ax.barh(y, hi - lo, left=lo, height=0.5, color=SERIES, alpha=0.35,
                    edgecolor=SERIES, linewidth=1)
            ax.plot(r["x_true"][j] * pct, y, "o", color=INK, markersize=6, zorder=3)
            g_lo, g_hi = r["ranges"][j]
            ax.annotate(f"{g_lo:.1f}–{g_hi:.1f} g", (hi, y), xytext=(8, 0),
                        textcoords="offset points", va="center",
                        fontsize=8, color=INK_2)
            rows.append(y)
            labels.append(ing)
            y -= 1
        # Group heading above each example's rows.
        ax.text(0, rows[-len(r["ingredients"])] + 0.6, r["name"],
                fontsize=9, fontweight="bold", color=INK, ha="left")
        y -= 0.8

    ax.set_yticks(rows, labels, fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Amount, % of serving", fontsize=9, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=SERIES, alpha=0.35, edgecolor=SERIES),
        plt.Line2D([], [], marker="o", color=INK, linestyle="none", markersize=6),
    ]
    ax.legend(handles, ["Amounts consistent with the rounded label", "True amount"],
              loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2,
              frameon=False, fontsize=8)

    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    for ext in (".pdf", ".png"):
        fig.savefig(path.with_suffix(ext), dpi=200, bbox_inches="tight")
    print(f"\nsaved {path.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    peanuts = analyze("Sweet peanuts (Section 3.1)", ["Peanuts", "Sugar"], [24, 6])
    flours = analyze("Flour blend (Section 3.2)",
                     ["All-purpose flour", "Bread flour"], [30, 20])
    flour_sugar = analyze("Flour and sugar (comparison)",
                          ["All-purpose flour", "Sugar"], [30, 20])

    report(peanuts, ["condition number 2.1 (two-line, unweighted)",
                     "all-line WLS 24.13, 6.00"])
    report(flours, ["cosine 0.99995", "weighted condition number ~57",
                    "total 48.1 to 50.1 g", "all-purpose 23.0 to 49.1 g",
                    "WLS std ~10 g per flour",
                    "label 180 kcal, 5 protein, 0.5 fat, 37 carb, 1 fiber, "
                    "0 sugars, 0 sodium"])
    report(flour_sugar, ["weighted condition number ~3.0"])

    plot([peanuts, flours], Path("figures/sec3_2_feasible_ranges"))
