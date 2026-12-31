"""Daily quantiles for the Saugeen at Walkerton."""
import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d
import base

YEAR = 365.25


def _flow(y, H, start):
    n = len(y)
    x = np.log(y)
    center = x.mean()
    x -= center
    # t indexes each last observed day, with the current origin appended.
    # Thin overlapping training windows, keeping all days in each window.
    t = np.r_[np.arange(40, n-H, 2), n-1]
    dates = (start.timetuple().tm_yday - 1 + np.arange(-n, 0)) % YEAR
    day = dates[t]

    def rolling(f, w, v=x):
        return f(v, w, origin=(w-1)//2)[t]

    level = x[t]
    lo = rolling(minimum_filter1d, 10)
    low = rolling(minimum_filter1d, 35)
    avg = rolling(uniform_filter1d, 30)
    peak = rolling(maximum_filter1d, 25)
    high = np.maximum(level, 0)
    dx = np.diff(x, prepend=x[0])
    slow = np.exp(-20*rolling(uniform_filter1d, 7, abs(dx)))
    s = np.arcsinh(12*dx[t])
    p = np.arcsinh(12*dx[t-1])
    state = np.array([np.ones_like(level), level, high, .2*level*level, lo, low, avg, peak,
                      np.minimum(level-lo, .5), s, s.clip(-.7, .7), abs(s), p,
                      abs(p), level-x[t-3], level-x[t-7], level-x[t-14], s*level, slow, slow*level])

    # Annual cycle, with seasonal variation in recession rates.
    k = np.arange(1, 11)[:, None]
    a = 2*np.pi/YEAR * k * day
    season = np.vstack((np.sin(a)/k, np.cos(a)/k))
    annual = np.vstack((season[:4], season[10:14]))
    interactions = [annual*v for v in (level, high, lo)]

    # Allow a local change in the response to accumulated runoff near thaw.
    # Center this transition one week before the historical center of
    # spring discharge, estimated anew from full observations.
    ice_out = (dates >= 45) & (dates < 135)
    thaw = np.average(dates[ice_out], weights=y[ice_out])
    z = (day-thaw+7)/15
    g = np.exp(-.5*z*z)
    runoff = np.log(rolling(uniform_filter1d, 30, np.exp(x)))
    spring = np.array([g, z*g, z*z*g])
    B = np.vstack([state, season, .5*np.vstack(interactions),
                   spring, spring*level, spring*runoff, g*slow, z*g*slow])

    # One direct ridge fit per horizon, sharing the same normal matrix.
    X = B[:, :-1]
    T = X*np.exp((t[:-1]-n)/9000)
    targets = np.lib.stride_tricks.sliding_window_view(x, H)[t[:-1]+1]
    coef = np.linalg.solve(T@X.T + 6*np.eye(len(B)), T@targets)
    mu = center + B[:, -1]@coef

    def diff(v):
        return v[:-1]-v[-1]

    # Near-term uncertainty depends strongly on the slope. Later, sample
    # residuals mainly from the same season, including past flood events.
    distance = (diff(day)+YEAR/2) % YEAR - YEAR/2
    state_dist = 2*diff(level)**2 + 5*diff(s)**2 + 2*diff(p)**2 + 6*diff(slow)**2
    i = np.flatnonzero(abs(distance) < 80)
    h = np.arange(1, H+1)
    d = distance[i, None]/(18+22/h)
    w = np.exp(-.5*(d*d + state_dist[i, None]/h) + (t[i, None]-n)/9000)
    r = targets[i] - X[:, i].T@coef
    order = np.argsort(r, axis=0)
    w = np.take_along_axis(w, order, axis=0)
    r = np.take_along_axis(r, order, axis=0)
    cdf = (w.cumsum(axis=0)-.5*w)/w.sum(axis=0)
    probs = np.arange(1, 10)/10
    err = np.array([np.interp(probs, u, v) for u, v in zip(cdf.T, r.T)]).T
    phase = (day[-1] + h - thaw + YEAR/2) % YEAR - YEAR/2
    return np.exp(mu+err), phase


def _combine(x, H, start, b):
    q, phase = _flow(x, H, start)
    # Downweight the fitted dynamics in records with many flat stretches.
    ties = np.mean(np.diff(x[-3650:]) == 0)
    long_weight = .4 + .4*(1-ties)**7
    h = np.arange(1, H+1)
    weight = long_weight + (1-long_weight)*np.exp(-h/6)
    # In autumn the historical gains are concentrated in the first week.
    if 9 <= start.month <= 11:
        weight *= np.minimum(1, 7/h)**2
    # Around the spring freshet, use the local residuals for the upper tail.
    upper = np.maximum(0, np.arange(9)-4)[:, None]/4
    weight = weight + (1-weight)*upper*np.exp(-.5*(phase/30)**2)
    mixed = weight*q + (1-weight)*b
    return np.maximum.accumulate(mixed, axis=0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)[-8192:]
        ok = np.isfinite(x) & (x > 0)
        if ok.sum() >= 5*365:
            if not ok.all():
                x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
            q = _combine(x, H, start, b)
            if q.shape == (9, H) and np.isfinite(q).all():
                return q
    except Exception:
        pass
    return b
