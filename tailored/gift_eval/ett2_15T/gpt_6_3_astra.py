from datetime import timedelta

import numpy as np
import base


def _quantiles(x, w):
    # Each row is a possible path. Interpolate at weighted rank midpoints.
    order = np.argsort(x, axis=0)
    z = np.take_along_axis(x, order, axis=0)
    v = w[order]
    c = np.cumsum(v, axis=0) - .5*v
    p = np.arange(1, 10)[:, None] * (w.sum()/10)
    i = (c[None] < p[:, None]).sum(axis=1).clip(1, len(x)-1)
    j = np.arange(x.shape[1])
    a = (p-c[i-1, j]) / (c[i, j]-c[i-1, j]+1e-20)
    return z[i-1, j] + a.clip(0, 1)*(z[i, j]-z[i-1, j])


def _load(y, H, name):
    low = name.startswith('low')
    active = 'useful' in name
    # Pool adjacent quarter-hours. The low side and reactive loads
    # can change level quickly, even from one week to the next.
    days = y[-40*96:].reshape(-1, 96)[::-1]
    r = np.arange(-3, 4)
    a = np.arange(len(days))[:, None]
    w = np.exp(-a/(6 if active and not low else 4) - (r/2)**2)
    # A change in switching state can persist for days. Prefer days
    # in the same regime, especially on the low side.
    if low or not active:
        level = days.mean(1)
        unit = np.mean(abs(y[96:]-y[:-96])) + 1e-7
        prior = level[2:16]
        shift = abs(level[:2].mean()-prior.mean())/max(unit, prior.std())
        strength = .15 if low else .5*np.clip(shift-2, 0, 1)
        w *= np.exp(-strength*np.minimum(((level-level[0])/unit)**2, 36))[:, None]
    paths = np.stack([np.roll(days, j, axis=1) for j in r], axis=1)
    q = _quantiles(paths.reshape(-1, 96), w.ravel())[:, np.arange(H)%96]

    # For the first day use changes from comparable starting states.
    h = np.arange(1, min(96, H)+1)
    i = (-96*np.arange(1, 71)[:, None]+np.arange(-1, 2)).ravel()
    i = i[i <= -len(h)]
    a = np.r_[i, 0]
    f = np.stack([y[a[:, None]-np.arange(1, k+1)].mean(1)
                  for k in (1, 4, 16, 96)], axis=1)
    dist = f[-1]-f[:-1]
    s = np.mean(abs(y[-21*96:] - y[-22*96:-96]))+1e-7
    d = np.minimum((dist[:, :3]/s)**2, 16).mean(1)
    w = np.exp(i/(96*21) - d*(1 if low else .6))
    delta = dist[:, :3] @ np.array([.35, .5, .15])
    decay = np.exp(-h/(48 if low else 192))
    paths = y[i[:, None]+h-1] + delta[:, None]*decay
    if low:
        paths += dist[:, 3, None]*(1-decay)
    local = _quantiles(paths, w)
    g = np.exp(-h/240) * np.clip((96-h)/48, 0, 1)
    q[:, :len(h)] += g*(local - q[:, :len(h)])
    return q


def _oil(y, H, start):
    n = len(y)
    # Annual cycle prior. Infer the local level and the time-of-day
    # distribution from deviations from this cycle.
    day = start.timetuple().tm_yday + np.arange(-n, H)/96
    annual = 15*np.cos((day-200)*(2*np.pi/365.25))
    z = y-annual[:n]
    days = z[-80*96:].reshape(-1, 96)[::-1]
    w = np.exp(-np.arange(len(days))/30)
    q = _quantiles(days, w)[:, np.arange(H)%96]

    # Learn the response to recent warming/cooling at this clock time.
    o = n-96*np.arange(3, 82)
    p = np.r_[o, n]
    f = np.stack([z[p-1]]+[z[p-1]-z[p-1-k]
                 for k in (2, 4, 8, 16, 24, 32, 48, 72, 96)], axis=1)
    f = (f-f.mean(0))/(f.std(0)+1e-6)
    w = np.exp((o-n)/(96*40))
    w *= np.ptp(y[o[:, None]+np.arange(-24, 24)], 1)>0
    x = f-np.average(f[:-1], 0, weights=w)
    h = np.arange(min(H, 216))
    target = z[o[:, None]+h] - z[o-1, None]
    xt = x[:-1].T*w
    beta = np.linalg.solve(xt@x[:-1]+8*np.eye(x.shape[1]), xt@target)
    w *= np.exp(-np.minimum((x[:-1]-x[-1])**2, 9).sum(1)/12)
    e = _quantiles(target-x[:-1]@beta, w)
    local = z[-1]+x[-1]@beta+e+.1*(e-e[4])
    g = (1-(h/216)**2)**2
    q[:, :len(h)] += g*(local-q[:, :len(h)])
    q += annual[n:]
    # Limit extrapolation when an unusually fast morning rise would
    # imply sustained heating well beyond typical sunny days.
    h = np.arange(min(H, 96))
    o = n-96*np.arange(1, 61)
    change = y[o[:, None]+h]-y[o-1, None]
    bounds = _quantiles(change, np.exp((o-n)/(96*30)))
    lo = np.minimum(bounds[0], 0)
    hi = np.maximum(bounds[-2], 0)
    delta = q[4, :len(h)]-y[-1]
    q[:, :len(h)] += (delta.clip(lo, hi)-delta)*np.clip((96-h)/48, 0, 1)
    return q


def _adjust(q, y, H, start, name):
    h = np.arange(H)
    near = np.clip((96-h)/48, 0, 1)
    if name == 'oil temperature':
        w = .8-.3*near
        q = (1-w)*q+w*_oil(y, H, start)
    else:
        p = _load(y, H, name)
        if name.startswith('low'):
            w = .5-.3*near
        elif name == 'high useless load':
            w = .6
        else:
            w = .4+.2*near
        q = (1-w)*q+w*p
        # Several meters report zero throughout a dead band.
        if (name.startswith('low') or 'useless' in name) and (y==0).any():
            edge = np.min(abs(y[y!=0]))
            snapped = np.where(abs(q)<.55*edge, 0,
                               np.sign(q)*np.maximum(abs(q), edge))
            q += .6*(snapped-q)
        if y.min()>=0:
            q = np.maximum(q, 0)
    # The recorder repeats the last sample of the 30th on the 31st.
    i = 0
    while i < H:
        d = start+timedelta(minutes=15*i)
        j = i+96-4*d.hour-d.minute//15
        if d.day == 31:
            q[:, i:j] = y[-1] if i == 0 else q[:, i-1:i]
        i = j
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)[-8192:]
        if len(y)<83*96 or m!=96 or not np.isfinite(y).all() or np.ptp(y)==0:
            return b
        q = _adjust(b, y, H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
