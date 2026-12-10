"""Stehman (2014) stratified estimators and the Olofsson et al. (2014) area estimate."""

import numpy as np

Z = 1.96  # 95%


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (NaN, NaN when n = 0)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return centre - half, centre + half


def stehman(y: np.ndarray, x: np.ndarray | None, h: np.ndarray, N_h: dict) -> tuple[float, float]:
    """Estimate and standard error (with finite population correction).

    y, x are per-point values and h the stratum of each point; N_h = pixels per stratum. x None gives the mean of y
    (e.g. overall accuracy), otherwise the ratio sum(y) / sum(x) (user's / producer's accuracy).
    """
    N = sum(N_h.values())
    Y = X = 0.0
    parts = []
    for s, Ns in N_h.items():
        ys = y[h == s]
        n = len(ys)
        if n < 2:  # stop rather than skip a stratum silently
            raise ValueError(
                f"stratum {s} has {n} point(s); the Stehman estimate needs at least 2 per stratum "
                "(report 'not estimable' + bounds instead)"
            )
        xs = np.ones(n) if x is None else x[h == s]
        Y += Ns * ys.mean()
        X += Ns * xs.mean()
        parts.append((Ns, n, ys, xs))
    if X == 0:
        return np.nan, np.nan
    R = Y / X if x is not None else Y / N
    var = 0.0
    for Ns, n, ys, xs in parts:
        fpc = 1 - n / Ns
        if x is None:
            var += (Ns / N) ** 2 * fpc * ys.var(ddof=1) / n
        else:
            s_xy = np.cov(ys, xs, ddof=1)[0, 1]
            var += Ns**2 * fpc * (ys.var(ddof=1) + R**2 * xs.var(ddof=1) - 2 * R * s_xy) / n
    if x is not None:
        var /= X**2
    return R, np.sqrt(max(var, 0.0))  # rounding can give a tiny negative variance when accuracy is 100%


def loss_area_ha(y: np.ndarray, h: np.ndarray, N_h: dict, px_ha: float) -> tuple[float, float]:
    """Total mapped area x stratified share of reference loss (y = 1 loss / 0 not, decided points), with its SE."""
    p, se = stehman(y, None, h, N_h)
    total = px_ha * sum(N_h.values())
    return p * total, se * total


def holm(p, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down over m tests: adjusted p-values and reject flags, both in the input order.

    In ascending order of p (k = 0, 1, ...), adjusted p = running max of min(1, (m - k) p); a test is rejected
    until the first p > alpha / (m - k), and none after it.
    """
    p = np.asarray(p, dtype=float)
    m = len(p)
    adjusted, reject = np.empty(m), np.zeros(m, bool)
    running, stopped = 0.0, False
    for k, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (m - k) * p[i]))
        adjusted[i] = running
        stopped = stopped or p[i] > alpha / (m - k)
        reject[i] = not stopped
    return adjusted, reject
