"""Five-minute freeway counts, in local time."""
import datetime as dt
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.special import stdtrit
import base


def _cycle(hours, levels):
    return CubicSpline(hours, levels + levels[:1], bc_type="periodic")


# Hand sketches in units of 1% of weekday midday flow. No station levels.
_WORK = _cycle(np.arange(0, 25, 2),
               [24, 13, 21, 85, 118, 103, 98, 108, 117, 113, 76, 52])
_SAT = _cycle([0, 3, 6, 9, 12, 15, 18, 20, 22, 24],
              [35, 15, 37, 89, 114, 115, 102, 74, 64])
_Q = stdtrit(4, np.arange(1, 10) / 10)[:, None] / np.sqrt(2)


def _bell(x):
    return np.exp(-0.5 * x * x)


def _features(start, ticks):
    day, clock = divmod(ticks + start.hour * 12 + start.minute // 5, 288)
    h = clock / 12
    dow = (start.weekday() + day) % 7
    # The two Monday holidays in the window have partial commute demand.
    holiday = np.isin(day, [(date - start.date()).days for date in
                           (dt.date(2018, 1, 15), dt.date(2018, 2, 19))])
    sun = dow == 6
    rest = (dow >= 5) + 0.5 * holiday
    work = 1 - rest

    eve = np.clip((h - 18) / 4, 0, 1)
    dawn = np.clip((4 - h) / 2, 0, 1)
    weekday = _WORK(h) * (1 + 0.1 * (dow == 4) * _bell((h - 12.5) / 1.5)
                          - 0.04 * ((dow == 0) | (dow == 4)) * _bell((h - 7) / 3))
    # Late traffic increases towards Friday. After midnight use the previous evening.
    weekday *= 1 + 0.06 * ((dow - 1.5) * eve + (dow - 2.5) * dawn)
    weekday += (dow == 4) * eve * (_SAT(h) - _WORK(h)) / 2
    weekend = _SAT(h - (sun | holiday) * 1.25 * _bell((h - 7) / 3))
    weekend *= 1 - 0.06 * sun * np.minimum(h / 5, 1)
    weekend += eve * (sun | holiday) * (_WORK(h) - weekend)
    mu = (work * weekday + rest * weekend) / 100

    # Basis functions for the overall level, night floor and directional peaks.
    early = _bell((h - 5.5) / 1.5)
    pm = _bell((h - 17) / 3)
    f = np.array([
        5 * mu, np.ones_like(h) / 4, _bell(np.minimum(h, 24 - h) / 3) / 10,
        (work * early + rest * _bell((h - 6) / 2) / 3) / 3,
        work * _bell((h - 8) / 2) / 4, work * pm / 5,
        _bell((h - 20) / 2) / 8, rest * mu / 10, work * (early - pm / 2) / 5
    ]).T
    return f, h, work, rest, mu


@lru_cache(maxsize=8)
def _design(start, n, H):
    # Cache only calendar-dependent calculations. Each bin spans 15 minutes.
    ticks = np.arange(-n, H, 3) + 1
    N = n // 3
    f, h, w, r, mu = _features(start, ticks)

    def outer(x):
        return x[:, None] * x[:N]

    # Covariances for time of day, same kind of day, and transient congestion.
    dh = np.abs(h[:, None] - h[:N])
    dh = np.minimum(dh, 24 - dh)
    lag = np.abs(ticks[:, None] - ticks[:N]) / 12
    K = f @ f[:N].T + outer(np.sqrt(mu)) / 100 * (
        _bell(dh / 2) + (outer(w) + outer(r)) * (_bell(dh) + _bell(dh / 0.4) / 2)
        + _bell(lag / 3) / 2 + np.exp(-2 * lag))
    K[np.arange(N), np.arange(N)] += mu[:N] / 500
    A = solve(K[:N], K[N:].T, assume_a="pos").T.copy()
    prior = (f ** 2).sum(1) + mu / 100 * (2.5 + 1.5 * (w ** 2 + r ** 2))
    var = prior[N:] - (A * K[N:]).sum(1)
    return A, mu[:N], K, np.maximum(var, 0)


def _forecast(y, H, start):
    z = y.reshape(-1, 3).mean(1)
    N = len(z)
    A, mu, K, var = _design(start, len(y), H)
    p = A @ z

    # On busy counters an abrupt daytime zero block can be an outage.
    # Keep recurring low-count and overnight observations.
    bad = (z == 0) & (mu > 0.5)
    if bad.any() and not np.any((y > 0) & (y <= 2)):
        ok = ~bad
        alt = K[N:, ok] @ solve(K[:N][ok][:, ok], z[ok], assume_a="pos")
        p = (p + 4 * alt) / 5
        if bad[-1]:
            p *= 1 - np.exp(-np.arange(len(p)) / 3)

    steps = np.arange(H)
    centers = 3 * np.arange(len(p)) + 1
    mean = np.interp(steps, centers, p.clip(y.min(), y.max()))
    # Add count noise to the conditional variance and allow heavy tails.
    level = z.mean() / mu.mean()
    scale = np.sqrt(mean + level ** 2 * np.interp(steps, centers, var))
    return np.maximum(mean + _Q * scale, 0)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, float), H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
