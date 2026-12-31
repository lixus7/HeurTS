"""Monthly US births. Fit a Gaussian process to log births per calendar day."""

from datetime import date

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtri

import base


def _calendar(start, n, h):
    # Ordinal 1 was a Monday. Difference cumulative weekday counts at
    # consecutive month boundaries, including the end of the final month.
    months = range(start.month - 1 - n, start.month + h)
    edges = np.array([date(start.year + i // 12, i % 12 + 1, 1).toordinal()
                      for i in months])
    counts = np.diff((edges[:, None] - 1 + np.arange(6, -1, -1)) // 7, axis=0)
    days = np.diff(edges)
    return days, counts / days[:, None] - 1 / 7


def _forecast(y, h, start):
    n = len(y)
    days, weekdays = _calendar(start, n, h)
    obs = np.flatnonzero(np.isfinite(y) & (y > 0))
    k = len(obs)
    if k < 24:
        raise ValueError("Too few observed months")

    # Leave missing observations out of the conditioning set, preserving time.
    t = np.concatenate((obs, np.arange(n, n + h)))
    age = t / 12
    log_rate = np.log(y[obs] / days[obs])

    # A persistent, mean-reverting growth rate around a mild demographic
    # drift. Integrating the growth covariance gives the level covariance.
    grid = np.arange(n + h)
    lag = np.abs(grid[:, None] - grid)
    velocity = .0025**2 * np.exp(-lag / 5)
    cov = velocity.cumsum(0).cumsum(1)
    if k < n:
        cov = cov[np.ix_(t, t)]
        lag = lag[np.ix_(t, t)]
    cov += .10**2
    prior = log_rate[:12].mean() + .01 * age

    # The 12 month effects sum to zero and evolve as random walks.
    # A linear change in the annual sine/cosine lets the peak shift slowly.
    same_month = (lag % 12 == 0) - 1 / 12
    cov += same_month * (.05**2 + .003**2 * np.minimum.outer(age, age))
    cov += .001**2 * np.outer(age, age) * np.cos(lag * np.pi / 6)

    # Jointly estimate weekday effects, with extra flexibility for weekends.
    w = weekdays[t]
    weekend = w[:, 5:].sum(axis=1)
    cov += .04**2 * (w @ w.T + 4 * np.outer(weekend, weekend))
    cov.flat[::len(t) + 1] += .006**2

    # In a joint Cholesky factor the lower-right block represents only
    # future shocks. Earlier columns propagate observed innovations.
    L = cholesky(cov, lower=True)
    innovations = solve_triangular(L[:k, :k], log_rate - prior[:k], lower=True)
    center = prior[k:] + L[k:, :k] @ innovations
    spread = np.linalg.norm(L[k:, k:], axis=1)

    # Recalibrate against recent one-step surprises with one year of
    # unit-variance shrinkage. Skip the first cycle of seasonal learning.
    recent = innovations[12:][-48:]
    spread *= np.sqrt((recent @ recent + 12) / (len(recent) + 12))
    z = ndtri(np.arange(1, 10) / 10)[:, None]
    return days[n:] * np.exp(center + z * spread)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float)[-144:], H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
