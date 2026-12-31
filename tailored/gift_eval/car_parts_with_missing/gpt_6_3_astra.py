"""Monthly intermittent demand for car parts."""
import numpy as np
import base


def _quantiles(y):
    a = np.asarray(y, dtype=float)
    idx = np.flatnonzero(np.isfinite(a))
    x = a[idx]
    if np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError("expected nonnegative counts")
    sold = np.flatnonzero(x)
    if not sold.size:
        return np.zeros(9)

    # A long initial run of observed zeros may precede product introduction.
    # Use the original month offsets for decay across gaps in the record.
    first = sold[0]
    late = first >= 12
    if late:
        idx, x = idx[first:], x[first:]
    w = np.exp2((idx - idx[-1]) / 6.0)
    months = w.sum()
    hits = w @ (x > 0)
    if hits == 0:
        return np.zeros(9)

    # Regularize towards infrequent sales, more weakly for late starters.
    strength = 0.5 if late else 1.0
    p = (hits + strength) / (months + 6 * strength)
    if not late:
        # Dampen the change from lifetime demand to the recent level.
        ratio = (w @ x / months + 0.5) / (x.mean() + 0.5)
        p *= np.clip(np.sqrt(ratio), 0.8, 1.1)

    # Positive demand: mix the observed lot sizes with a geometric tail.
    # Cap bulk orders only when estimating the geometric distribution's mean.
    counts = np.bincount(x.astype(int), weights=w)[1:]
    empirical = np.cumsum(counts[::-1])[::-1] / hits
    size = (w @ np.minimum(x, 4) + 3) / (hits + 2)
    geometric = (1 - 1 / size) ** np.arange(counts.size)
    # Invert P(Y >= j) for j=1,...,max(x), breaking ties downwards.
    survival = p * (empirical + geometric) / 2
    tail = np.arange(9, 0, -1)[:, None] / 10
    return (survival > tail + 1e-12).sum(axis=1).astype(float)


def predict(y, H, m, freq, start, name):
    try:
        q = _quantiles(y)
        return np.repeat(q[:, None], H, axis=1)
    except Exception:
        return base.base(y, H, m, freq, start, name)
