"""Shared data and helpers for the sec*.py scripts.

- USDA nutrient values and the matrix A built from them
- FDA label rounding, and its inverse (the window of true values behind a
  printed number)
- least squares fits and the uniform-rounding covariance (A^T W A)^-1
- the range of recipes consistent with a label (linear programming)
- figure colors
"""

import numpy as np
from scipy.optimize import linprog, nnls

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

NUTRIENTS = ["kcal", "fat", "carb", "protein", "sugars", "fiber", "sodium"]

# Per 100 g, USDA FoodData Central (SR Legacy). Order matches NUTRIENTS.
# Sodium is in mg; everything else is in g (kcal for energy).
USDA = {
    "Peanuts":           [567, 49.2, 16.1, 25.8, 4.7, 8.5, 18],    # FDC 172430
    "Sugar":             [387, 0.0, 99.98, 0.0, 99.8, 0.0, 1],     # FDC 169655
    "All-purpose flour": [364, 0.98, 76.31, 10.33, 0.27, 2.7, 2],  # FDC 169761
    "Bread flour":       [361, 1.66, 72.53, 11.98, 0.31, 2.4, 2],  # FDC 168896
    "Oats":              [379, 6.52, 67.7, 13.15, 0.99, 10.1, 6],  # FDC 173904
    "Butter":            [717, 81.11, 0.06, 0.85, 0.06, 0.0, 11],  # FDC 173430, unsalted
    "Salt":              [0, 0.0, 0.0, 0.0, 0.0, 0.0, 38758],      # FDC 173468
}

# FDA rounding rules (21 CFR 101.9), simplified to the cases we need.
# Each rule is a list of bands (lower, upper, step): a true value in
# [lower, upper) is rounded to the nearest `step`; step 0 means "print 0".
INF = np.inf
GRAM_RULE = [(0, 0.5, 0), (0.5, INF, 1)]  # carb, protein, sugars, fiber
ROUNDING = {
    "kcal":    [(0, 5, 0), (5, 50, 5), (50, INF, 10)],
    "fat":     [(0, 0.5, 0), (0.5, 5, 0.5), (5, INF, 1)],
    "carb":    GRAM_RULE,
    "protein": GRAM_RULE,
    "sugars":  GRAM_RULE,
    "fiber":   GRAM_RULE,
    "sodium":  [(0, 5, 0), (5, 140, 5), (140, INF, 10)],
}


def ingredient_matrix(names):
    """A[i, j] = amount of nutrient i in one gram of ingredient j."""
    return np.array([USDA[n] for n in names], dtype=float).T / 100


# ---------------------------------------------------------------------------
# Rounding
# ---------------------------------------------------------------------------

def round_label(nutrient, value):
    """Apply the FDA rounding rule to one true nutrient total."""
    for lower, upper, step in ROUNDING[nutrient]:
        if lower <= value < upper:
            return 0.0 if step == 0 else step * np.floor(value / step + 0.5)
    raise ValueError(f"{nutrient} = {value} is outside every band")


def label_interval(nutrient, printed):
    """Range [lo, hi] of true values that would print as `printed`.

    Each band contributes the values it rounds to `printed`; the answer is
    their union. For example, fat printed as 0.5 g means the true value is in
    [0.5, 0.75): values below 0.5 g would have printed as 0.
    """
    pieces = []
    for lower, upper, step in ROUNDING[nutrient]:
        if step == 0:
            lo, hi = (lower, upper) if printed == 0 else (np.nan, np.nan)
        else:
            lo, hi = max(lower, printed - step / 2), min(upper, printed + step / 2)
        if lo < hi:
            pieces.append((lo, hi))
    lo, hi = min(p[0] for p in pieces), max(p[1] for p in pieces)
    # Sanity check: both ends of the interval really do print as `printed`.
    eps = 1e-9
    assert round_label(nutrient, lo + eps) == printed
    assert round_label(nutrient, hi - eps) == printed
    return lo, hi


def make_label(A, x):
    """The printed label for recipe x."""
    return np.array([round_label(n, v) for n, v in zip(NUTRIENTS, A @ x)])


def label_bounds(label):
    """(m, 2) array: the window [lo, hi] of true values behind each line."""
    return np.array([label_interval(n, p) for n, p in zip(NUTRIENTS, label)])


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def weights(label):
    """W = diag(12 / Delta_i^2), where Delta_i is the width of the window of
    true values that prints as label line i (Section 2.5)."""
    widths = np.diff(label_bounds(label), axis=1).ravel()
    return np.diag(12 / widths**2)


def least_squares(A, b, W=None):
    """Ordinary (W=None) or weighted least squares estimate of x."""
    if W is None:
        return np.linalg.lstsq(A, b, rcond=None)[0]
    sqrtW = np.sqrt(W)
    return np.linalg.lstsq(sqrtW @ A, sqrtW @ b, rcond=None)[0]


def ordered_least_squares(A, b, W):
    """Weighted least squares with x >= 0 and x_1 >= x_2 >= ... >= x_n
    (columns of A must be in ingredient-list order, heaviest first).

    Write x = U d, where U is upper triangular with all ones and d >= 0:
    x_n = d_n, x_{n-1} = d_{n-1} + d_n, ... Every such x is nonnegative and
    in order, and every nonnegative ordered x arises this way, so the problem
    becomes nonnegative least squares in d.
    """
    n = A.shape[1]
    U = np.triu(np.ones((n, n)))
    sqrtW = np.sqrt(W)
    d, _ = nnls(sqrtW @ A @ U, sqrtW @ b)
    return U @ d


def predicted_std(A, W):
    """Standard deviation of each WLS estimate under the uniform rounding
    model: square roots of the diagonal of (A^T W A)^-1."""
    return np.sqrt(np.diag(np.linalg.inv(A.T @ W @ A)))


def weighted_cond(A, W, normalize=False):
    """Condition number of W^(1/2) A.

    With normalize=True, each column is first scaled to length 1. Then the
    condition number measures only how similar the ingredients' profiles are,
    not how large their columns happen to be. (Salt's column is huge, because
    it is almost pure sodium, so without this every recipe containing salt
    looks badly conditioned even though salt is recovered almost exactly.)
    """
    M = np.sqrt(W) @ A
    if normalize:
        M = M / np.linalg.norm(M, axis=0)
    return np.linalg.cond(M)


# ---------------------------------------------------------------------------
# What the label can and cannot tell us
# ---------------------------------------------------------------------------

def feasible_range(A, label, c):
    """Smallest and largest value of c @ x over every recipe x >= 0 whose
    label rounds to `label`. This is two linear programs."""
    bounds = label_bounds(label)
    A_ub = np.vstack([A, -A])  # lo <= A x <= hi
    b_ub = np.concatenate([bounds[:, 1], -bounds[:, 0]])
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None)).fun
    hi = -linprog(-c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None)).fun
    return lo, hi


# ---------------------------------------------------------------------------
# Figure colors
# ---------------------------------------------------------------------------

INK, INK_2 = "#0b0b0b", "#52514e"
SERIES, SERIES_2 = "#2a78d6", "#eb6834"  # categorical slots 1 and 2, in order
GRID, AXIS = "#e4e3df", "#c3c2b7"
