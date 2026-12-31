"""Forecast a group of series together with a forecaster that reads one series at a time.

The series of a group end at the same moment. One common course is taken out of the group, the forecaster
predicts this course and what remains of each series, and the two forecasts are added again. The result moves
the forecast that the forecaster makes for the series alone by a fixed share. Nothing is trained.
"""
import re
import numpy as np

PER_DAY = {"S": 86400, "T": 1440, "H": 24}


def period(freq, n):
    """Steps after which the usual course repeats."""
    k = re.match(r"(\d*)([A-Za-z]+)", freq)
    mult, unit = int(k.group(1) or 1), {"min": "T", "h": "H", "s": "S", "MIN": "T", "Y": "A", "YE": "A", "QE": "Q", "ME": "M"}.get(k.group(2), k.group(2))
    if unit in PER_DAY:
        return max(1, PER_DAY[unit] // mult), 7
    if unit == "D":
        return (7 if mult == 1 else 1), 4
    if unit == "W":
        return (52, 2) if n >= 5 * 52 else (1, 4)
    return {"M": (12, 3), "Q": (4, 3)}.get(unit, (1, 3))


def clean(x):
    """Fill gaps and bring one series to a common scale. Returns None if there is too little to work with."""
    n, g = len(x), np.isfinite(x)
    if n < 8 or g.mean() < .7:
        return None
    x = np.interp(np.arange(n), np.flatnonzero(g), x[g])
    mid = np.median(np.abs(x - np.median(x)))
    low = .1 * (mid + 1e-3 * np.abs(x - x.mean()).mean() + 1e-12) if x.min() >= 0 else None
    z = x if low is None else np.sqrt(x + low)
    if z.std() < 1e-9 * (1 + np.abs(z).max()):
        return None
    return (z - z.mean()) / z.std(), z.mean(), z.std(), low


def common(Z, p, rep):
    """The course that the departures from the usual pattern share, its weight in each series, and the rest."""
    n = len(Z)
    rep = min(rep, max(1, (n - 8) // p - 1))
    if n < (rep + 1) * p + 8:
        r = Z[1:] - Z[:-1]
    else:
        r = Z[rep * p:] - np.mean([Z[rep * p - k * p:n - k * p] for k in range(1, rep + 1)], 0)
    s = r.std(0) + 1e-9
    r = np.clip(r / s, -5, 5)
    v = np.linalg.eigh(r.T @ r / len(r))[1][:, -1]
    f, rf = (Z / s) @ v, r @ v
    b = (rf @ r) / (rf @ rf + 1e-12) * s
    return f, b, Z - np.outer(f, b)


def medians(Y, H, m, freq, predict, least=4):
    """Median forecasts of each series from the group, None where the group cannot help. predict(y, H, m, freq) -> quantiles x H."""
    out, C = [None] * len(Y), {}
    for i, y in enumerate(Y):
        c = clean(np.asarray(y, float)[-8192:])
        if c is not None:
            C[i] = c
    left = sorted(C, key=lambda i: -len(C[i][0]))
    while len(left) >= least:                       # longest first, so that a short series does not cut the others
        top = [i for i in left if len(C[i][0]) >= .5 * len(C[left[0]][0])]
        left = [i for i in left if i not in set(top)]
        if len(top) < least:
            continue
        n = min(len(C[i][0]) for i in top)
        Z = np.stack([C[i][0][-n:] for i in top], 1)
        f, b, E = common(Z, *period(freq, n))
        run = lambda x: np.sort(np.asarray(predict(x / (x.std() + 1e-9), H, m, freq), float), 0)[4] * (x.std() + 1e-9)
        F = run(f)
        for j, i in enumerate(top):
            _, mu, sd, low = C[i]
            z = (b[j] * F + run(E[:, j])) * sd + mu
            z = z if low is None else np.maximum(np.maximum(z, 0) ** 2 - low, 0)
            out[i] = z if np.isfinite(z).all() else None
    return out


def shift(q, mid, share):
    """Move the quantile forecast q toward the group median by a share."""
    return q if mid is None else np.sort(q + share * (mid - np.sort(q, 0)[4]), 0)
