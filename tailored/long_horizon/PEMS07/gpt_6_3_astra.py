"""Five-minute freeway counts, in local time."""
from datetime import date
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import expit, ndtri
import base


def _weekday(days):
    # Memorial Day and Independence Day have little commuter traffic.
    off = (days == date(2017, 5, 29).toordinal()) | (days == date(2017, 7, 4).toordinal())
    return np.where(off, 6, (days - 1) % 7)


def _traffic(t, origin):
    """Dimensionless prior. The station's daytime level is unknown."""
    days = origin + t // 24
    h = t % 24
    d = _weekday(days)
    work = d < 5
    sat, sun = d == 5, d == 6

    # Later, more gradual starts on weekends. Separate commute peaks.
    onset = np.select([sat, sun], [7, 8.5], 5.25)
    rise = expit((h - onset) / np.where(work, .5, 1.1))
    am = work * np.exp(-.5 * (h - 7.3)**2)
    pm = work * np.exp(-.5 * ((h - 16.5) / 2)**2)
    day = 1 + .08*sat + .03*sun + .05*(d == 4)*np.exp(-.5*((h - 11)/2)**2)

    # Assign trips after midnight to the preceding evening.
    end = _weekday(days - (h < 12))
    u = (h + 12) % 24 - 12
    delay = np.where(end == 4, .8, np.where(end == 5, 1.25, 0))
    dusk = expit((u + 5 + .5*(end >= 5)) / .5)
    tail = (.55 + .04*np.minimum(end, 4)) * expit(delay - 1 - u)
    p = .14 + (day - .14)*rise*np.where(h < 12, 1, 1 - dusk)
    p += tail*np.where(h < 12, 1, dusk) + .13*am + .1*pm
    p *= 1 - .03*(d == 1)
    return p, rise, am, pm, work, expit(2*(h - 19))


@lru_cache(maxsize=8)
def _model(origin, slot, n, steps):
    """Cache only calendar-dependent matrices, never any observations."""
    t = (slot + np.arange(-n, steps)*3 + 1.5) / 12
    p, rise, am, pm, work, evening = _traffic(t, origin)

    # Gaussian process with station effects for night traffic, direction
    # of commuting, timing of the morning rise and weekend intensity.
    noise = (1 + p) / 2
    dark = (1 - rise + evening) * noise
    ramp = 4*rise*(1 - rise)
    rush = am + pm
    features = np.stack([
        4*p, (~work)*p, dark - 1.5*rush, dark, am - pm, rush,
        ramp, 1.5*ramp*work - pm, evening*p - am, ramp*(~work) + dark
    ], axis=1)
    K = features @ features[:n].T

    # Smooth daily deviations shared more strongly within the same day type.
    dt = np.abs(t[:, None] - t[:n])
    ds = (dt + 12) % 24 - 12
    same = work[:, None] == work[:n]
    local = (noise + rush/2) * np.where(work, 1, .75)
    daily = np.exp(-.5*ds**2) + .25*np.exp(-2*ds**2)
    K += daily * (.25 + .75*same) * np.outer(local, local[:n])

    # Non-repeating disturbances, slow level changes and observation noise.
    transient = .5*np.exp(-dt/2) + .5*np.exp(-4*dt)
    K += transient * np.outer(noise, noise[:n])
    drift = (t - t[0]) / 192
    K += np.minimum(drift[:, None], drift[:n]) * np.outer(p, p[:n])
    K[np.arange(n), np.arange(n)] += .25*noise[:n]**2
    chol = cho_factor(K[:n], lower=True)

    # Posterior variance at each forecast time, in relative units.
    diag = (features**2).sum(1) + 1.25*local**2 + noise**2 + drift*p**2
    L = solve_triangular(chol[0], K[n:].T, lower=True)
    var = diag[n:] - (L**2).sum(0)
    return p, K[n:], chol, var, noise[n:]


def point(y, H, start):
    # Work on quarter-hour averages, aligned to the end of this history.
    n = len(y) // 3
    v = y[-3*n:].reshape(n, 3).mean(1)
    slot = start.hour*12 + start.minute//5
    p, cross, chol, var, noise = _model(start.toordinal(), slot, n, (H+2)//3 + 1)
    level = np.median(v / p[:n])
    z = v - level*p[:n]
    alpha = cho_solve(chol, z)
    f = p[n:]*level + cross @ alpha

    i = np.arange(H)
    j = np.arange(len(f))*3 + 1
    mid = np.interp(i, np.r_[-2, j], np.r_[v[-1], f])
    # Retain fresh information inside the last quarter hour for a few steps.
    mid += .5*(y[-1] - v[-1])*np.exp(-i/4)
    scale2 = (z @ alpha) / n
    jitter2 = np.mean(np.diff(y)**2) / 2
    spread = np.sqrt(np.interp(i, j, 1.5*var*scale2 + noise**2*jitter2))
    return mid.clip(0), spread


def predict(y, H, m, freq, start, name):
    try:
        y = np.asarray(y, float)[-720:]
        if np.ptp(y) == 0:
            return np.full((9, H), y[-1])
        f, s = point(y, H, start)
        q = np.maximum(0, f + ndtri(np.arange(1, 10)/10)[:, None]*s)
        # Preserve the estimated mean when the lower tail hits zero.
        q *= f / np.maximum(q.mean(0), 1e-12)
        if np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
